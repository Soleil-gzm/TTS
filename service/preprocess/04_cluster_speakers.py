"""04_cluster：按说话人/信道多样性对 fake、real 分别聚类，抽 500 条/类。

用法（先 conda activate tts-env，再直接 python）:
    cd /home/zimeng/work/projects/TTS/service/preprocess
    python 04_cluster_speakers.py                # 按 pipeline_config.yaml 跑
    python 04_cluster_speakers.py --run           # 无视 enabled 强制跑
    python 04_cluster_speakers.py --print-config # 只打印配置不跑
    python 04_cluster_speakers.py --elbow          # 只跑 K 选择（肘部/silhouette 扫 K）

输出（与 03 保持同目录）:
    {out_dir}/cluster_embeddings_{cat}.npy      # 每条 wav 的说话人 embedding（192 维）
    {out_dir}/cluster_tags.jsonl               # 每条 wav 的 cluster_tag（fake_c0 / real_c3 ...）
    {out_dir}/cluster_summary.json             # K 值、每 cluster 样本数、silhouette 分数
    {out_dir}/subset_{cat}_500.jsonl           # 按比例抽出来的 500 条（含 tag）

设计:
    - fake、real 各自独立 KMeans，不跨域聚类（避免最大信号被"真假"主导）
    - tag 格式: "<cat>_c<K>"，如 fake_c2 / real_c5；不同域编号独立
    - 抽数按 cluster 大小比例分层抽样，保证多样性
    - 重复跑直接读已落盘的 embeddings，不重新推理（除非 --force-embed）

只读保护:
    - 输入 wav 一律 wave.open(path, 'rb') 只读，绝不修改原 wav
"""
import argparse
import json
import os
import wave
from pathlib import Path

# 强制 HuggingFace / SpeechBrain 走离线模式，不校验远程文件
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("SPEECHBRAIN_SKIP_DOWNLOAD", "1")

import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "pipeline_config.yaml"

EXPECT_SR = 8000
TARGET_SR = 16000  # ECAPA 输入统一到 16k


def load_cfg(step: str, config_path: Path | None = None) -> dict:
    import yaml
    path = config_path or DEFAULT_CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))[step]


# ---------------- wav 读取（与 03 保持一致） ----------------
def read_wav_pcm(path: Path):
    """读 16bit PCM wav，返回 (sr, samples_float32[-1,1])。只读。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if sw != 2:
        raise ValueError(f"{path.name}: 非 16bit PCM (sampwidth={sw})")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)
    if sr != TARGET_SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, TARGET_SR)
        pcm = resample_poly(pcm, TARGET_SR // g, sr // g).astype(np.float32)
    return TARGET_SR, pcm


# ---------------- 说话人 embedding 提取 ----------------
_ecapa_model = None
_ecapa_model_dir = None


def get_ecapa(model_dir: str | None = None):
    """懒加载 SpeechBrain ECAPA-TDNN，全局单例。

    model_dir: 本地模型目录（含 embedding_model.ckpt / hyperparams.yaml）；
               None 时用全局缓存路径 _ecapa_model_dir。
    """
    global _ecapa_model, _ecapa_model_dir
    target_dir = model_dir or _ecapa_model_dir
    if _ecapa_model is None or (target_dir and target_dir != _ecapa_model_dir):
        import torch
        from speechbrain.inference.speaker import SpeakerRecognition
        # offline 模式：source/savedir 都指向本地目录，overrides 只覆盖 hyperparams.yaml 里已有的 key
        _ecapa_model = SpeakerRecognition.from_hparams(
            source=target_dir,
            savedir=target_dir,
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            overrides={"pretrained_path": target_dir},
        )
        _ecapa_model_dir = target_dir
    return _ecapa_model


def embed_one(path: Path, model_dir: str | None = None) -> np.ndarray:
    """提取单条 wav 的 192 维说话人 embedding（L2 归一化）。"""
    import torch
    model = get_ecapa(model_dir)
    sr, pcm = read_wav_pcm(path)
    # SpeechBrain encode_batch 接受 (wavs_tensor, lengths_tensor) 或直接 wavs_tensor
    t = torch.from_numpy(pcm).float().unsqueeze(0)  # (1, T)
    lengths = torch.tensor([1.0])
    emb = model.encode_batch(t, lengths)  # shape: (1, 1, 192)
    v = emb.squeeze().cpu().numpy().astype(np.float32)
    # L2 归一化
    norm = np.linalg.norm(v) + 1e-8
    return v / norm


def torch_tensor(pcm: np.ndarray, sr: int):
    """把 numpy 转成 speechbrain 需要的张量。"""
    import torch
    t = torch.from_numpy(pcm).float().unsqueeze(0)  # (1, T)
    lengths = torch.tensor([1.0])
    return t, lengths


# ---------------- 遍历 wav ----------------
def iter_wavs(data_root, cats):
    """扫 data_root/<cat>/*.wav，返回 [(cat, path), ...]。"""
    files = []
    for cat in cats:
        cat_dir = Path(data_root) / cat
        if not cat_dir.is_dir():
            print(f"[warn] {cat_dir} 不存在，跳过")
            continue
        ws = sorted(cat_dir.glob("*.wav"))
        files.extend([(cat, p) for p in ws])
    if not files:
        raise FileNotFoundError(f"{data_root}/<cat>/*.wav 下没找到任何 wav")
    return files


# ---------------- K 选择（肘部 + silhouette） ----------------
def choose_k(X, k_range=(4, 20)):
    """扫 K，返回 (best_k, scores dict)。silhouette 优先，fallback 到 inertia 拐点。"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    ks = list(range(k_range[0], k_range[1] + 1))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=8, random_state=42).fit(X)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X, km.labels_) if len(X) > k else 0.0)
    best_k = ks[int(np.argmax(sils))]
    return best_k, {"ks": ks, "inertia": inertias, "silhouette": sils}


# ---------------- 主流程 ----------------
def run(cfg, force_elbow_only=False, force_embed=False):
    import torch  # noqa: F401  (确认环境能 import)
    data_root = Path(cfg["data_root"])
    out_dir = Path(cfg.get("out_dir") or cfg["data_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = cfg.get("categories", ["fake", "real"])
    target_n = int(cfg.get("target_n_per_cat", 500))
    k_fixed = cfg.get("k_fixed")  # 若指定则跳过 elbow
    elbow_range = tuple(cfg.get("elbow_range", [4, 20]))
    model_dir = cfg.get("ecapa_model_dir")  # 本地 ECAPA 模型目录

    files = iter_wavs(data_root, cats)
    print(f"待聚类 {len(files)} 条, cats={cats}, target_n={target_n}/cat")

    summary = {}

    # tag 总表在循环外只打开一次，避免 per-cat 重复 "w" 覆盖
    tag_path = out_dir / "cluster_tags.jsonl"
    f_tag = tag_path.open("w", encoding="utf-8")

    for cat in cats:
        cat_files = [p for c, p in files if c == cat]
        if not cat_files:
            continue
        n = len(cat_files)
        print(f"\n=== [{cat}] {n} 条 ===")

        # 1) 提取/加载 embedding
        emb_path = out_dir / f"cluster_embeddings_{cat}.npy"
        if emb_path.exists() and not force_embed:
            X = np.load(emb_path)
            print(f"  复用已有 embedding: {emb_path.name} shape={X.shape}")
        else:
            print(f"  提取 embedding (ECAPA-TDNN, model={model_dir or 'speechbrain在线'} )...")
            embs = []
            for i, p in enumerate(cat_files):
                embs.append(embed_one(p, model_dir=model_dir))
                if (i + 1) % 100 == 0:
                    print(f"    {i+1}/{n}")
            X = np.stack(embs)
            np.save(emb_path, X)

        # 2) 选 K
        if k_fixed:
            best_k = int(k_fixed)
            print(f"  使用固定 K={best_k}")
        else:
            best_k, scores = choose_k(X, elbow_range)
            print(f"  elbow 选定 K={best_k} (silhouette={max(scores['silhouette']):.3f})")
            summary[f"{cat}_k_scores"] = scores

        if force_elbow_only:
            summary[cat] = {"n": n, "best_k": best_k}
            continue

        # 3) 聚类
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
        labels = km.labels_

        # 4) 每 cluster 大小
        cluster_counts = {int(k): int((labels == k).sum()) for k in range(best_k)}
        print(f"  各 cluster 样本数: {cluster_counts}")

        # 5) 分层抽样抽 target_n 条
        rng = np.random.default_rng(42)
        selected_idx = []
        # 按 cluster 大小比例分配名额
        quota = {}
        remaining = target_n
        active_clusters = [k for k in range(best_k) if cluster_counts[k] > 0]
        # 第一轮：按比例取
        for k in active_clusters:
            share = round(target_n * cluster_counts[k] / n)
            share = min(share, cluster_counts[k])
            quota[k] = share
            remaining -= share
        # 第二轮：把剩余名额分给样本最多的 cluster（直到分完或用尽）
        while remaining > 0:
            progressed = False
            for k in sorted(active_clusters, key=lambda x: -cluster_counts[x]):
                if remaining <= 0:
                    break
                if quota[k] < cluster_counts[k]:
                    quota[k] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

        for k in active_clusters:
            idx_in_k = np.where(labels == k)[0]
            take = min(quota[k], len(idx_in_k))
            chosen = rng.choice(idx_in_k, size=take, replace=False)
            selected_idx.extend(chosen.tolist())

        selected_idx = sorted(selected_idx)

        # 6) 写 tag 落盘（所有文件，不只抽中的）
        # 文件已在循环外打开，这里只 write，不再 open
        for p, lab in zip(cat_files, labels):
            f_tag.write(json.dumps({
                "category": cat,
                "file_name": p.name,
                "rel_path": str(p.relative_to(data_root)),
                "cluster_id": int(lab),
                "cluster_tag": f"{cat}_c{int(lab)}",
            }, ensure_ascii=False) + "\n")

        # 7) 写抽出的 subset
        subset_path = out_dir / f"subset_{cat}_{target_n}.jsonl"
        with subset_path.open("w", encoding="utf-8") as f_sub:
            for i in selected_idx:
                lab = int(labels[i])
                f_sub.write(json.dumps({
                    "category": cat,
                    "file_name": cat_files[i].name,
                    "rel_path": str(cat_files[i].relative_to(data_root)),
                    "cluster_id": lab,
                    "cluster_tag": f"{cat}_c{lab}",
                }, ensure_ascii=False) + "\n")

        summary[cat] = {
            "n": n,
            "best_k": best_k,
            "cluster_counts": cluster_counts,
            "quota": quota,
            "selected": len(selected_idx),
            "tag_path": str(tag_path),
            "subset_path": str(subset_path),
        }
        print(f"  抽中 {len(selected_idx)} 条 -> {subset_path.name}")

    f_tag.close()

    # 8) 汇总
    summary_path = out_dir / "cluster_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已写: {summary_path}")


def main():
    ap = argparse.ArgumentParser(description="04_cluster：说话人/信道多样性聚类 + 抽 500/类")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--run", action="store_true", help="无视 enabled 强制跑")
    ap.add_argument("--print-config", action="store_true")
    ap.add_argument("--elbow", action="store_true", help="只跑 K 选择不输出 subset")
    ap.add_argument("--force-embed", action="store_true", help="强制重新提取 embedding")
    args = ap.parse_args()

    config_path = Path(args.config) if args.config else None
    cfg = load_cfg("step_04_cluster", config_path=config_path)
    print(f"配置文件: {config_path or DEFAULT_CONFIG_PATH}")
    print("配置:", json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.print_config:
        return
    if not cfg.get("enabled") and not args.run and not args.elbow:
        print("enabled=false，跳过。加 --run 或 --elbow 跑。")
        return
    run(cfg, force_elbow_only=args.elbow, force_embed=args.force_embed)


if __name__ == "__main__":
    main()

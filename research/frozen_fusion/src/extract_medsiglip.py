"""
MedSigLIP-448 image embeddings (D49 companion encoder). Runs in envs/medgemma2. Label-free.
Official processor (448 px); stores the pooled image embedding (get_image_features) and its L2-normalised copy.
Usage: python src/extract_medsiglip.py [--conds I0_full ...] [--limit N]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "google/medsiglip-448"
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}


@torch.inference_mode()
def main(conds, limit, threads):
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(threads)
    proc = AutoProcessor.from_pretrained(MODEL)
    m = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
    M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    for cond in conds:
        paths = list(M[COND[cond]])[:limit]
        t0, E = time.time(), []
        for b in range(0, len(paths), 8):
            ims = []
            for p in paths[b:b + 8]:
                with Image.open(p) as im:
                    ims.append(im.convert("RGB"))
            x = proc(images=ims, return_tensors="pt")
            f = m.get_image_features(**x)
            f = getattr(f, "pooler_output", f)
            E.append(f.float().numpy())
            if b % 200 == 0:
                print(cond, b, round(time.time() - t0), "s", flush=True)
        E = np.concatenate(E)
        np.savez(os.path.join(FF, "cache", f"medsiglip_P0_{cond}.npz"), idx=M.idx.values[:len(paths)], emb=E,
                 emb_l2=E / np.linalg.norm(E, axis=1, keepdims=True))
        print(json.dumps({"cond": cond, "n": len(E), "dim": E.shape[1], "finite": bool(np.isfinite(E).all()),
                          "s_per_img": round((time.time() - t0) / len(E), 2)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["I0_full"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    main(a.conds, a.limit, a.threads)

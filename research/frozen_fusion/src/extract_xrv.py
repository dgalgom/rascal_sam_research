"""
P4.2 — Frozen TorchXRayVision DenseNet121 "all" (M05): label-free feature extraction for I0–I3.

Preprocessing P0 (native, official XRV recipe) from the original-resolution export:
  grey uint8 -> xrv.datasets.normalize(img, 255) ([-1024, 1024]) -> XRayCenterCrop -> XRayResizer(224)
Outputs per condition (restricted cache, keyed by manifest idx):
  logits  (N, 18)  raw classifier outputs (pre sigmoid / operating-point normalisation) — used for modelling
  scores  (N, 18)  library forward() output (sigmoid + op_norm) — audit only
  gap     (N, 1024) pooled features (stored; not used in P4.2)
  crop_retained (N,) share of the export's non-zero pixels (I0: of the image area) kept by the centre crop
Checks: frozen weights unchanged, finite outputs, logits reproduce forward(), batch-size and repeat parity.
Usage: python src/extract_xrv.py [--workers 8] [--pad] [--conditions I0_full I1_experts ...]
  --pad: sensitivity B (D37), pad to square before the official crop; cache tag P0pad
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torchxrayvision as xrv
from PIL import Image

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = "densenet121-res224-all"
WFILE = os.path.expanduser("~/.torchxrayvision/models_data/nih-pc-chex-mimic_ch-google-openi-kaggle-"
                           "densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt")
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
CROP, RESIZE = xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)


def preprocess(args):
    path, is_full, pad = args
    g = np.asarray(Image.open(path).convert("L"))
    if pad:  # sensitivity B (D37): pad the short side with black to a centred square, so the crop removes nothing
        h, w = g.shape
        s = max(h, w)
        sq = np.zeros((s, s), dtype=g.dtype)
        sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
        g = sq
    h, w = g.shape
    s = min(h, w)
    y0, x0 = h // 2 - s // 2, w // 2 - s // 2
    if is_full:
        kept = s * s / (h * w)
    else:
        nz = g > 0
        kept = float(nz[y0:y0 + s, x0:x0 + s].sum() / max(nz.sum(), 1)) if nz.any() else np.nan
    x = xrv.datasets.normalize(g, 255)[None, ...]
    x = RESIZE(CROP(x))
    return x.astype(np.float32), kept


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def infer(model, x):
    f = model.features2(x)
    logits = model.classifier(f)
    scores = model(x)
    return logits.numpy(), scores.numpy(), f.numpy()


def main(workers, conditions, pad=False):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    m = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    model = xrv.models.DenseNet(weights=WEIGHTS).eval()
    model.requires_grad_(False)
    h0 = state_hash(model)
    meta = {"model": "M05 TorchXRayVision DenseNet121 (" + WEIGHTS + ")", "xrv_version": xrv.__version__,
            "torch_version": torch.__version__, "weights_file_sha256": hashlib.sha256(open(WFILE, "rb").read()).hexdigest(),
            "state_dict_sha256": h0, "pathologies": list(model.pathologies),
            "preprocessing": "P0pad (pad to square, then official XRV)" if pad else "P0 native",
            "conditions": {}}
    os.makedirs(os.path.join(FF, "cache"), exist_ok=True)
    for cond in conditions:
        t0 = time.time()
        paths = [(p, cond == "I0_full" and not pad, pad) for p in m[COND[cond]]]
        L, S, G, K = [], [], [], []
        t_pre = t_inf = 0.0
        with Pool(workers) as pool:
            for b in range(0, len(paths), 64):
                ta = time.time()
                out = pool.map(preprocess, paths[b:b + 64], chunksize=4)
                x = torch.from_numpy(np.stack([o[0] for o in out]))
                tb = time.time()
                lg, sc, gp = infer(model, x)
                t_pre += tb - ta; t_inf += time.time() - tb
                L.append(lg); S.append(sc); G.append(gp); K += [o[1] for o in out]
                if b == 0:  # parity checks on the first batch
                    lg1 = np.concatenate([infer(model, x[i:i + 1])[0] for i in range(8)])
                    lg2 = infer(model, x[:8])[0]
                    chk = {"batch1_vs_batch_maxabs": float(np.abs(lg1 - lg[:8]).max()),
                           "repeat_maxabs": float(np.abs(lg2 - lg[:8]).max()),
                           "logits_reproduce_forward_maxabs": float(np.abs(
                               xrv.models.op_norm(torch.sigmoid(torch.from_numpy(lg)), model.op_threshs).numpy() - sc).max()),
                           "input_range": [float(x.min()), float(x.max())]}
        L, S, G, K = np.concatenate(L), np.concatenate(S), np.concatenate(G), np.array(K, dtype=float)
        ok = bool(np.isfinite(L).all() and np.isfinite(G).all())
        np.savez(os.path.join(FF, "cache", f"xrv_all_{TAG}_{cond}.npz"), idx=m.idx.values, logits=L, scores=S,
                 gap=G, crop_retained=K, pathologies=np.array(model.pathologies))
        meta["conditions"][cond] = {"n": int(len(L)), "finite": ok, "seconds_total": round(time.time() - t0, 1),
                                    "seconds_preprocess": round(t_pre, 1), "seconds_inference": round(t_inf, 1),
                                    "ms_per_image_inference": round(1000 * t_inf / len(L), 1),
                                    "crop_retained": {k: round(float(v), 4) for k, v in zip(
                                        ["min", "p01", "median"], np.nanquantile(K, [0, .01, .5]))},
                                    "crop_retained_below_0.95": int(np.nansum(K < 0.95)), **chk}
        print(cond, json.dumps(meta["conditions"][cond]), flush=True)
    meta["weights_unchanged"] = state_hash(model) == h0
    with open(os.path.join(FF, "results", f"P4_2_extraction_xrv_{TAG}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("weights unchanged:", meta["weights_unchanged"])


if __name__ == "__main__":
    a = sys.argv
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
    conds = [c for c in (a[a.index("--conditions") + 1:] if "--conditions" in a else list(COND)) if c in COND]
    PAD = "--pad" in a
    TAG = "P0pad" if PAD else "P0"
    main(w, conds, PAD)

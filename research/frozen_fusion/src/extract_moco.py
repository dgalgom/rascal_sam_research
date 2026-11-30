"""
P4.4 — Frozen MoCo encoder from Meta CovidPrognosis (M01 fallback: no public SIP prognosis head).
Checkpoint chosen a priori: mimic-chexpert_lr_0.01_bs_128_fd_128_qs_65536.pt (official models.yaml; plan example).
Loading follows cp_examples/sip_finetune/sip_finetune.py: torchvision densenet121(num_classes=128), keys
"model.encoder_q.*". Representation: relu(features) -> global average pool (1,024-d, before the MoCo projection head).
Preprocessing = the SIP validation transform (train_sip.py): PIL mode "F" -> Resize(224) -> CenterCrop(224) ->
ToTensor -> HistogramNormalize (0–255) -> TensorToRGB. Upstream code pinned in third_party/CovidPrognosis.
Outputs (restricted): cache/moco_P0_<cond>.npz (emb 1024, proj 128); results/P4_4_extraction_moco.json.
Usage: python src/extract_moco.py [--workers 8] [--conditions ...]
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from PIL import Image
from torchvision import models, transforms

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# load the upstream transforms file directly (the package __init__ imports pytorch_lightning, not needed here)
_spec = importlib.util.spec_from_file_location(
    "cp_transforms", os.path.join(FF, "third_party", "CovidPrognosis", "covidprognosis", "data", "transforms.py"))
_cpt = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_cpt)
Compose, HistogramNormalize, TensorToRGB = _cpt.Compose, _cpt.HistogramNormalize, _cpt.TensorToRGB

CKPT = os.path.join(FF, "models", "moco", "mimic-chexpert_lr_0.01_bs_128_fd_128_qs_65536.pt")
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
TF = Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(), HistogramNormalize(),
              TensorToRGB()])


def prep(path):
    with Image.open(path) as img:
        im = img.convert("F")
    return TF({"image": im})["image"].numpy().astype(np.float32)


def load():
    sd = torch.load(CKPT, map_location="cpu")["state_dict"]
    st = {k[len("model.encoder_q."):]: v for k, v in sd.items() if k.startswith("model.encoder_q.")}
    feat_dim = sd["model.encoder_q.classifier.weight"].shape[0]
    m = models.densenet121(num_classes=feat_dim)
    missing = m.load_state_dict(st, strict=True)
    m.eval().requires_grad_(False)
    return m, {"n_tensors_loaded": len(st), "projection_dim": int(feat_dim), "strict_load": str(missing)}


def state_hash(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def infer(m, x):
    f = Fn.adaptive_avg_pool2d(Fn.relu(m.features(x)), 1).flatten(1)
    return f.numpy(), m.classifier(f).numpy()


def main(workers, conds):
    torch.set_num_threads(8)
    M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    m, info = load()
    h0 = state_hash(m)
    meta = {"model": "M01 CovidPrognosis MoCo encoder (DenseNet121), pooled pre-projection features",
            "checkpoint": os.path.basename(CKPT), "checkpoint_sha256": hashlib.sha256(open(CKPT, "rb").read()).hexdigest(),
            "upstream_commit": "9c753d1156f0f04c3bec213aa4b1d0cc39a2f71d", "torch": torch.__version__, **info,
            "preprocessing": "P0 = SIP validation transform", "conditions": {}}
    with torch.inference_mode():  # forward() equivalence of the pooled path
        x0 = torch.from_numpy(prep(M.path_full[0])[None])
        meta["classifier_path_matches_forward_maxabs"] = float((m(x0) - m.classifier(
            Fn.adaptive_avg_pool2d(Fn.relu(m.features(x0)), 1).flatten(1))).abs().max())
    for cond in conds:
        t0 = time.time(); E, P = [], []; t_pre = t_inf = 0.0
        paths = list(M[COND[cond]])
        with mp.get_context("spawn").Pool(workers) as pool:  # spawn: forking after torch threads start deadlocks
            for b in range(0, len(paths), 64):
                ta = time.time()
                x = torch.from_numpy(np.stack(pool.map(prep, paths[b:b + 64], chunksize=4)))
                tb = time.time()
                e, p = infer(m, x)
                t_pre += tb - ta; t_inf += time.time() - tb
                E.append(e); P.append(p)
                if b == 0:
                    e1 = np.concatenate([infer(m, x[i:i + 1])[0] for i in range(4)])
                    chk = {"single_vs_batch_maxabs": float(np.abs(e1 - e[:4]).max()),
                           "repeat_maxabs": float(np.abs(infer(m, x[:4])[0] - e[:4]).max()),
                           "input_range": [float(x.min()), float(x.max())]}
        E, P = np.concatenate(E), np.concatenate(P)
        np.savez(os.path.join(FF, "cache", f"moco_P0_{cond}.npz"), idx=M.idx.values, emb=E, proj=P)
        meta["conditions"][cond] = {"n": len(E), "finite": bool(np.isfinite(E).all()),
                                    "seconds_total": round(time.time() - t0, 1), "seconds_preprocess": round(t_pre, 1),
                                    "seconds_inference": round(t_inf, 1),
                                    "ms_per_image_inference": round(1000 * t_inf / len(E), 1),
                                    "emb_dim": int(E.shape[1]), "n_zero_variance_dims": int((E.std(0) == 0).sum()), **chk}
        print(cond, json.dumps(meta["conditions"][cond]), flush=True)
    meta["weights_unchanged"] = state_hash(m) == h0
    json.dump(meta, open(os.path.join(FF, "results", "P4_4_extraction_moco.json"), "w"), indent=1)
    print("weights unchanged:", meta["weights_unchanged"])


if __name__ == "__main__":
    a = sys.argv
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
    conds = [c for c in (a[a.index("--conditions") + 1:] if "--conditions" in a else list(COND)) if c in COND]
    main(w, conds)

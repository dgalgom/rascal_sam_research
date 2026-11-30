"""
P4.4 — Frozen CheXFound (M07; ViT-L/16, 512 px, 4 register tokens). Runs in envs/chexfound (torch 2.2.2 CPU; no
xFormers, so the upstream code falls back to standard attention). Upstream code pinned in third_party/CheXFound
(commit 7e288d06). Checkpoint: official Google Drive folder ("Guide to CheXFound with GLoRI"): teacher_checkpoint.pth
+ config.yaml.
Model building and key remapping follow notebooks/chexfound_example.ipynb; the loaded backbone must account for every
backbone tensor (asserted). Preprocessing = make_classification_eval_transform(resize 512, crop 512): RGB ->
Resize(512, bicubic) -> CenterCrop(512) -> ToTensor -> per-image min-max rescale -> ImageNet normalisation.
Representations (label-free): cls = normalised CLS token of the last block (primary, 1,024-d); patch_mean = mean of
the normalised patch tokens of the last block (registered ablation). The GLoRI pathology head is not used here.
Outputs (restricted): cache/chexfound_P0_<cond>.npz; results/P4_4_extraction_chexfound.json.
Usage: envs/chexfound/bin/python src/extract_chexfound.py [--workers 6] [--conditions ...]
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
from omegaconf import OmegaConf
from PIL import Image

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(FF, "third_party", "CheXFound"))
# the chexfound.data package imports dataset modules (skimage etc.); load the upstream transforms file directly
_spec = importlib.util.spec_from_file_location(
    "cf_transforms", os.path.join(FF, "third_party", "CheXFound", "chexfound", "data", "transforms.py"))
_cft = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_cft)
make_classification_eval_transform = _cft.make_classification_eval_transform
from chexfound.models import build_model  # noqa: E402

MD = os.path.join(FF, "models", "chexfound")
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
TF = make_classification_eval_transform(resize_size=512, crop_size=512)
BS = 4


def prep(path):
    with Image.open(path) as img:
        return TF(img.convert("RGB")).numpy().astype(np.float32)


def load():
    cfg = OmegaConf.load(os.path.join(MD, "config.yaml"))
    model, dim = build_model(cfg.student, only_teacher=True, img_size=cfg.crops.global_crops_size)
    sd = torch.load(os.path.join(MD, "teacher_checkpoint.pth"), map_location="cpu")["teacher"]
    new = {}
    for k, v in sd.items():  # exact remapping of the official notebook
        if k.startswith("backbone"):
            ls = k.split(".")
            new[".".join([ls[1], *ls[3:]]) if "blocks" in k else ".".join(ls[1:])] = v
        else:
            new[k] = v
    res = model.load_state_dict(new, strict=False)
    unexpected = [k for k in res.unexpected_keys if not k.startswith(("dino_head", "ibot_head"))]
    assert not res.missing_keys and not unexpected, (res.missing_keys[:5], unexpected[:5])
    model.eval().requires_grad_(False)
    return model, {"embed_dim": int(dim), "n_backbone_tensors": len([k for k in new if not k.startswith(("dino_head", "ibot_head"))]),
                   "ignored_head_tensors": len(res.unexpected_keys), "missing": len(res.missing_keys)}


def state_hash(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def infer(m, x):
    (patch, cls), = m.get_intermediate_layers(x, n=1, return_class_token=True)
    return cls.numpy(), patch.mean(1).numpy()


def main(workers, conds):
    torch.set_num_threads(10)
    M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    t0 = time.time()
    m, info = load()
    h0 = state_hash(m)
    logp = os.path.join(FF, "results", "P4_4_extraction_chexfound.json")
    meta = {"model": "M07 CheXFound ViT-L/16 (teacher), normalised last-block CLS token", "torch": torch.__version__,
            "upstream_commit": "7e288d06532f24abedb7d00781185c36727d9d69", "load_seconds": round(time.time() - t0, 1),
            "checkpoint_sha256": hashlib.sha256(open(os.path.join(MD, "teacher_checkpoint.pth"), "rb").read()).hexdigest(),
            "config_sha256": hashlib.sha256(open(os.path.join(MD, "config.yaml"), "rb").read()).hexdigest(),
            **info, "preprocessing": "P0 = official eval transform (512)", "conditions": {}}
    if os.path.exists(logp):
        meta["conditions"] = json.load(open(logp)).get("conditions", {})
    for cond in conds:
        t1 = time.time(); C, Pm = [], []; t_pre = t_inf = 0.0
        paths = list(M[COND[cond]])
        with mp.get_context("spawn").Pool(workers) as pool:  # spawn: forking after torch threads start deadlocks
            for b in range(0, len(paths), 32):
                ta = time.time()
                x = torch.from_numpy(np.stack(pool.map(prep, paths[b:b + 32], chunksize=2)))
                tb = time.time()
                for k in range(0, len(x), BS):
                    c, p = infer(m, x[k:k + BS]); C.append(c); Pm.append(p)
                t_pre += tb - ta; t_inf += time.time() - tb
                if b == 0:
                    c1 = np.concatenate([infer(m, x[i:i + 1])[0] for i in range(2)])
                    chk = {"single_vs_batch_maxabs": float(np.abs(c1 - C[0][:2]).max()),
                           "repeat_maxabs": float(np.abs(infer(m, x[:2])[0] - C[0][:2]).max()),
                           "input_range": [float(x.min()), float(x.max())]}
                if b % 320 == 0:
                    print(cond, b, round(time.time() - t1), "s", flush=True)
        C, Pm = np.concatenate(C), np.concatenate(Pm)
        np.savez(os.path.join(FF, "cache", f"chexfound_P0_{cond}.npz"), idx=M.idx.values, cls=C, patch_mean=Pm)
        meta["conditions"][cond] = {"n": len(C), "finite": bool(np.isfinite(C).all() and np.isfinite(Pm).all()),
                                    "seconds_total": round(time.time() - t1, 1), "seconds_preprocess": round(t_pre, 1),
                                    "seconds_inference": round(t_inf, 1),
                                    "ms_per_image_inference": round(1000 * t_inf / len(C), 1), "cls_dim": int(C.shape[1]), **chk}
        print(cond, json.dumps(meta["conditions"][cond]), flush=True)
        json.dump(meta, open(logp, "w"), indent=1)
    meta["weights_unchanged"] = state_hash(m) == h0
    json.dump(meta, open(logp, "w"), indent=1)
    print("weights unchanged:", meta["weights_unchanged"])


if __name__ == "__main__":
    a = sys.argv
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 6
    conds = [c for c in (a[a.index("--conditions") + 1:] if "--conditions" in a else list(COND)) if c in COND]
    main(w, conds)

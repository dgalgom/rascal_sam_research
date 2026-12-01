"""
P4.4 sensitivity (D39) — CheXFound GLoRI pathology head: 40 source-task logits per image, I0–I3. Label-free.
Runs in envs/chexfound. The head is the official GLoRI checkpoint (glori.pth); the classifier variant is the one the
official notebook selects: the last "best_classifier" in results_eval_linear.json
(linear:blocks=4:avgpool=False:lr=0_0005000000). Input = the last 4 blocks' normalised patch tokens
(get_intermediate_layers(n=4, return_class_token=True)), same 512 px eval transform as extract_chexfound.py.
Class order = the official notebook's class_name list (40 labels). Sanity check: the notebook's example images
(notebooks/images/<class>.jpg) must score high for their own class.
Outputs (restricted): cache/glori_P0_<cond>.npz (logits N x 40); results/P4_4_extraction_glori.json.
Usage: envs/chexfound/bin/python src/extract_glori.py [--workers 4] [--conditions ...]
"""
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_chexfound as ecf  # noqa: E402  (model loading, transform, prep)

FF = ecf.FF
_spec = importlib.util.spec_from_file_location(
    "cf_glori", os.path.join(FF, "third_party", "CheXFound", "chexfound", "eval", "classification", "glori.py"))
_g = importlib.util.module_from_spec(_spec)
sys.modules["cf_glori"] = _g  # torch.jit.script (GroupFC) needs the module registered to read its source
_spec.loader.exec_module(_g)
CLASSES = ['Adenopathy', 'Atelectasis', 'Azygos Lobe', 'Calcification of the Aorta', 'Cardiomegaly', 'Clavicle Fracture',
           'Consolidation', 'Edema', 'Emphysema', 'Enlarged Cardiomediastinum', 'Fibrosis', 'Fissure', 'Fracture',
           'Granuloma', 'Hernia', 'Hydropneumothorax', 'Infarction', 'Infiltration', 'Kyphosis', 'Lobar Atelectasis',
           'Lung Lesion', 'Lung Opacity', 'Mass', 'Nodule', 'Normal', 'Pleural Effusion', 'Pleural Other',
           'Pleural Thickening', 'Pneumomediastinum', 'Pneumonia', 'Pneumoperitoneum', 'Pneumothorax',
           'Pulmonary Embolism', 'Pulmonary Hypertension', 'Rib Fracture', 'Round(ed) Atelectasis',
           'Subcutaneous Emphysema', 'Support Devices', 'Tortuous Aorta', 'Tuberculosis']
COND = ecf.COND
BS = 4


def best_name():
    lines = open(os.path.join(ecf.MD, "results_eval_linear.json")).read().split("\n")
    return json.loads(lines[-3])["best_classifier"]["name"]  # exactly as the official notebook


def load_glori(name):
    head = _g.GLoRI(num_classes=40, decoder_embedding=768, initial_num_features=4 * 1024, use_n_blocks=4,
                    multiview=False, cat_cls=False)
    sd = torch.load(os.path.join(ecf.MD, "glori.pth"), map_location="cpu")["model"]
    pre = f"classifiers_dict.{name}."
    sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    head.load_state_dict(sub, strict=True)
    return head.eval().requires_grad_(False), len(sub)


@torch.inference_mode()
def infer(backbone, head, x):
    feats = backbone.get_intermediate_layers(x, n=4, return_class_token=True)
    return head([feats]).numpy()


def sanity(backbone, head):
    d = os.path.join(FF, "third_party", "CheXFound", "notebooks", "images")
    out = {}
    for fn in sorted(os.listdir(d)):
        cls = os.path.splitext(fn)[0]
        if cls not in CLASSES and cls != "Pleural Effusion":
            continue
        lg = infer(backbone, head, torch.from_numpy(ecf.prep(os.path.join(d, fn))[None]))[0]
        j = CLASSES.index(cls)
        out[cls] = {"prob_own_class": round(float(1 / (1 + np.exp(-lg[j]))), 3),
                    "rank_own_class_of_40": int((lg > lg[j]).sum()) + 1}
    return out


def main(workers, conds):
    torch.set_num_threads(10)
    M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    backbone, info = ecf.load()
    name = best_name()
    head, n_t = load_glori(name)
    h0 = ecf.state_hash(backbone)
    logp = os.path.join(FF, "results", "P4_4_extraction_glori.json")
    meta = {"model": "CheXFound backbone + official GLoRI head (40 source-task logits)", "classifier": name,
            "n_head_tensors": n_t, "glori_sha256": hashlib.sha256(open(os.path.join(ecf.MD, "glori.pth"), "rb").read()).hexdigest(),
            "classes": CLASSES, "sanity_notebook_images": sanity(backbone, head), "conditions": {}, **info}
    print(json.dumps(meta["sanity_notebook_images"]), flush=True)
    for cond in conds:
        t1 = time.time(); L = []; t_inf = 0.0
        paths = list(M[COND[cond]])
        with mp.get_context("spawn").Pool(workers) as pool:  # spawn: forking after torch threads start deadlocks
            for b in range(0, len(paths), 32):
                x = torch.from_numpy(np.stack(pool.map(ecf.prep, paths[b:b + 32], chunksize=2)))
                tb = time.time()
                for k in range(0, len(x), BS):
                    L.append(infer(backbone, head, x[k:k + BS]))
                t_inf += time.time() - tb
                if b == 0:
                    l1 = np.concatenate([infer(backbone, head, x[i:i + 1]) for i in range(2)])
                    chk = {"single_vs_batch_maxabs": float(np.abs(l1 - L[0][:2]).max())}
                if b % 320 == 0:
                    print(cond, b, round(time.time() - t1), "s", flush=True)
        L = np.concatenate(L)
        np.savez(os.path.join(FF, "cache", f"glori_P0_{cond}.npz"), idx=M.idx.values, logits=L, classes=np.array(CLASSES))
        meta["conditions"][cond] = {"n": len(L), "n_nonfinite_rows": int((~np.isfinite(L).all(1)).sum()),
                                    "seconds_total": round(time.time() - t1, 1),
                                    "ms_per_image_inference": round(1000 * t_inf / len(L), 1), **chk}
        print(cond, json.dumps(meta["conditions"][cond]), flush=True)
        json.dump(meta, open(logp, "w"), indent=1)
    meta["weights_unchanged"] = ecf.state_hash(backbone) == h0
    json.dump(meta, open(logp, "w"), indent=1)
    print("weights unchanged:", meta["weights_unchanged"], flush=True)


if __name__ == "__main__":
    a = sys.argv
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    conds = [c for c in (a[a.index("--conditions") + 1:] if "--conditions" in a else list(COND)) if c in COND]
    main(w, conds)

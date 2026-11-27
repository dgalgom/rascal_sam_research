"""
P4.3 — Frozen COVID-Net models (M02–M04): label-free extraction for I0–I3. Runs in envs/tf_legacy (TF 2.15,
TF1 graphs through tf.compat.v1). Preprocessing and tensors follow the upstream scripts exactly:
  severity (GEO, OPC; inference_severity.py): cv2.imread -> crop top 8% -> central square crop -> resize 480 ->
      /255; input_1:0, keras_learning_phase:0 = False; logits MLP/dense_1/MatMul:0 (3 classes);
      score = sum(softmax * [1/6, 1/2, 5/6]); 0–8 scale = score * 8
  CXR-3 (inference.py --is_medusa_backbone): input_2:0 = resize 480 of the whole image (no crop) /255;
      input_1:0 = MEDUSA 256x256 grey, per-image standardised; softmax/Softmax:0 = [negative, positive]
Outputs (restricted cache): cache/covidnet_P0_<cond>.npz; aggregate log results/P4_3_extraction_covidnet.json.
Usage: envs/tf_legacy/bin/python src/extract_covidnet.py [--models S-GEO S-OPC ...] [--conditions ...]
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
tf.logging.set_verbosity(tf.logging.ERROR)

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(FF, "models", "covidnet")
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
SEV_VALS = np.array([1 / 6, 1 / 2, 5 / 6])  # upstream score_prediction(softmax, 1/3)
BS = 8


# ---------------------------------------------------------------- upstream preprocessing (data.py)
def crop_top(img, percent=0.15):
    return img[int(img.shape[0] * percent):]


def central_crop(img):
    size = min(img.shape[0], img.shape[1])
    oh, ow = int((img.shape[0] - size) / 2), int((img.shape[1] - size) / 2)
    return img[oh:oh + size, ow:ow + size]


def process_image_file(filepath, size, top_percent=0.08, crop=True):
    img = cv2.imread(filepath)
    img = crop_top(img, percent=top_percent)
    if crop:
        img = central_crop(img)
    return cv2.resize(img, (size, size))


def process_image_file_medusa(filepath, size):
    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (size, size)).astype("float64")
    img -= img.mean()
    img /= img.std()
    return np.expand_dims(img, -1)


def prep_sev(p):
    return process_image_file(p, 480, top_percent=0.08).astype("float32") / 255.0


def prep_cxr3(p):
    return (process_image_file(p, 480, top_percent=0, crop=False).astype("float32") / 255.0,
            process_image_file_medusa(p, 256).astype("float32"))


# ---------------------------------------------------------------- models
class Graph:
    def __init__(self, folder):
        self.folder = os.path.join(MD, folder)
        self.g = tf.Graph()
        with self.g.as_default():
            self.saver = tf.train.import_meta_graph(os.path.join(self.folder, "model.meta"))
            self.sess = tf.Session(graph=self.g, config=tf.ConfigProto(intra_op_parallelism_threads=8,
                                                                       inter_op_parallelism_threads=2))
            self.saver.restore(self.sess, os.path.join(self.folder, "model"))

    def t(self, name):
        return self.g.get_tensor_by_name(name)

    def var_hash(self):
        h = hashlib.sha256()
        with self.g.as_default():
            for v in sorted(tf.global_variables(), key=lambda v: v.name):
                h.update(v.name.encode()); h.update(self.sess.run(v).tobytes())
        return h.hexdigest()


class Severity(Graph):
    kind = "severity"

    def run(self, x):
        lg = self.sess.run(self.t("MLP/dense_1/MatMul:0"),
                           {self.t("input_1:0"): x, self.t("keras_learning_phase:0"): False})
        sm = np.exp(lg - lg.max(1, keepdims=True)); sm /= sm.sum(1, keepdims=True)
        return {"logits": lg, "score01": sm @ SEV_VALS}


class CXR3(Graph):
    kind = "cxr3"

    def run(self, x):
        xi, xm = x
        p = self.sess.run(self.t("softmax/Softmax:0"), {self.t("input_2:0"): xi, self.t("input_1:0"): xm})
        return {"softmax": p}


MODELS = {"S-GEO": Severity, "S-OPC": Severity, "SEV-GEO": Severity, "SEV-OPC": Severity, "CXR-3": CXR3}


def stack(items, kind):
    if kind == "cxr3":
        return (np.stack([a for a, _ in items]), np.stack([b for _, b in items]))
    return np.stack(items)


def main(models, conditions, workers=8):
    m = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    logp = os.path.join(FF, "results", "P4_3_extraction_covidnet.json")
    meta = json.load(open(logp)) if os.path.exists(logp) else {"models": {}, "runs": {}}
    for name in models:
        t0 = time.time()
        net = MODELS[name](f"COVIDNet-{name}")
        files = sorted(os.listdir(net.folder))
        h0 = net.var_hash()
        meta["models"][name] = {"files": {f: hashlib.sha256(open(os.path.join(net.folder, f), "rb").read()).hexdigest()
                                          for f in files}, "variables_sha256": h0,
                                "load_seconds": round(time.time() - t0, 1), "tf_version": tf.VERSION}
        prep = prep_cxr3 if net.kind == "cxr3" else prep_sev
        for cond in conditions:
            t1 = time.time()
            paths = list(m[COND[cond]])
            outs, t_pre, t_inf = [], 0.0, 0.0
            with Pool(workers) as pool:
                for b in range(0, len(paths), 64):
                    ta = time.time()
                    items = pool.map(prep, paths[b:b + 64], chunksize=4)
                    tb = time.time()
                    for k in range(0, len(items), BS):
                        outs.append(net.run(stack(items[k:k + BS], net.kind)))
                    t_pre += tb - ta; t_inf += time.time() - tb
                    if b == 0:  # parity: single-image vs batch, and repeat
                        one = [net.run(stack(items[i:i + 1], net.kind)) for i in range(4)]
                        key = "logits" if net.kind == "severity" else "softmax"
                        single = np.concatenate([o[key] for o in one])
                        batch = np.concatenate([o[key] for o in outs])[:4]
                        rep = net.run(stack(items[:4], net.kind))[key]
                        chk = {"single_vs_batch_maxabs": float(np.abs(single - batch).max()),
                               "repeat_maxabs": float(np.abs(rep - batch).max())}
            res = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
            np.savez(os.path.join(FF, "cache", f"covidnet_{name}_P0_{cond}.npz"), idx=m.idx.values, **res)
            fin = all(np.isfinite(v).all() for v in res.values())
            summ = {k: [round(float(x), 4) for x in np.quantile(v if v.ndim == 1 else v[:, -1], [0, .5, 1])]
                    for k, v in res.items()}
            meta["runs"][f"{name}/{cond}"] = {"n": len(paths), "finite": fin, "seconds_total": round(time.time() - t1, 1),
                                              "seconds_preprocess": round(t_pre, 1), "seconds_inference": round(t_inf, 1),
                                              "ms_per_image_inference": round(1000 * t_inf / len(paths), 1),
                                              "min_median_max": summ, **chk}
            print(name, cond, json.dumps(meta["runs"][f"{name}/{cond}"]), flush=True)
            json.dump(meta, open(logp, "w"), indent=1)
        meta["models"][name]["variables_unchanged"] = net.var_hash() == h0
        json.dump(meta, open(logp, "w"), indent=1)
        net.sess.close()


if __name__ == "__main__":
    a = sys.argv
    models = [x for x in (a[a.index("--models") + 1:] if "--models" in a else list(MODELS)) if x in MODELS]
    conds = [x for x in (a[a.index("--conditions") + 1:] if "--conditions" in a else list(COND)) if x in COND]
    main(models, conds)

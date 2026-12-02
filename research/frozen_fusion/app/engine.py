"""
Inference engine for the clinician app (runs in envs/chexfound). Everything stays on this machine.

Pipeline: read DICOM / PNG / JPEG -> 8-bit grey -> CheXFound official eval transform (512 px, bicubic resize of the
short side, centre crop) -> one backbone pass -> CLS (mortality head) + last-4-block tokens (GLoRI findings head).
Risk = mean over the main head; 95% interval = 2.5th–97.5th percentiles over 200 bootstrap heads (uncertainty of the
fitted head only; the frozen backbone is fixed). Heatmap (on request): gradient x activation of the mortality logit at
the input of the last transformer block, per 16 px patch (an approximate attribution, not an exact CAM).
"""
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(FF, "src"))
import extract_chexfound as ecf  # noqa: E402
import extract_glori as eg  # noqa: E402

N_REG, GRID = 4, 32


class Engine:
    def __init__(self, threads=8):
        torch.set_num_threads(threads)
        self.model, _ = ecf.load()
        self.glori, _ = eg.load_glori(eg.best_name())
        b = np.load(os.path.join(HERE, "bundle", "heads.npz"))
        self.B = {k: b[k] for k in b.files}
        self.meta = json.load(open(os.path.join(HERE, "bundle", "meta.json")))
        self.W = self.B["W"].astype(np.float64)
        self.P = self.B["P"]
        self.classes = self.meta["glori_classes"]

    # ---------------------------------------------------------------- input
    @staticmethod
    def read(path):
        """Returns (8-bit grey PIL image, info dict)."""
        info = {"format": "image", "photometric": None}
        with open(path, "rb") as fh:
            head = fh.read(132)
        if path.lower().endswith((".dcm", ".dicom")) or head[128:132] == b"DICM":
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
            ds = pydicom.dcmread(path)
            a = apply_modality_lut(ds.pixel_array, ds).astype(np.float64)
            try:
                a = apply_voi_lut(a, ds).astype(np.float64)
            except Exception:
                pass
            pi = str(getattr(ds, "PhotometricInterpretation", ""))
            if pi == "MONOCHROME1":
                a = a.max() - a
            lo, hi = np.percentile(a, [0.5, 99.5])
            a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
            img = Image.fromarray(a.astype(np.uint8), "L")
            info.update(format="DICOM", photometric=pi or None,
                        view=str(getattr(ds, "ViewPosition", "")) or None)
        else:
            img = Image.open(path)
            img.load()
            img = img.convert("L")
        info["size"] = img.size
        return img, info

    @staticmethod
    def model_view(img):
        """The 512 px centre crop the model sees (for display)."""
        w, h = img.size
        s = 512 / min(w, h)
        r = img.resize((max(512, round(w * s)), max(512, round(h * s))), Image.BICUBIC)
        L, T = (r.size[0] - 512) // 2, (r.size[1] - 512) // 2
        return r.crop((L, T, L + 512, T + 512))

    def tensor(self, img):
        return torch.from_numpy(ecf.TF(img.convert("RGB")).numpy()[None].astype(np.float32))

    # ---------------------------------------------------------------- checks
    def qc(self, img, cls_vec):
        g = np.asarray(img.resize((256, 256)), np.float64)
        out = []
        w, h = img.size
        out.append(("Resolution", "pass" if min(w, h) >= 512 else "warn",
                    f"{w}×{h} px" + ("" if min(w, h) >= 512 else ": below 512 px, the model upsamples it")))
        blank = g.std() < 8
        out.append(("Not blank", "fail" if blank else "pass",
                    "image is (almost) uniform" if blank else f"grey-level SD {g.std():.0f}"))
        r = slice(77, 179)
        contrast = g[r, 115:141].mean() - np.r_[g[r, 38:90].ravel(), g[r, 166:218].ravel()].mean()
        out.append(("Polarity", "pass" if contrast > -30 else "warn",
                    "bones bright, lungs dark" if contrast > -30 else
                    "centre darker than lungs: check the image is not inverted"))
        ar = max(w, h) / min(w, h)
        out.append(("Aspect ratio", "pass" if ar <= 1.6 else "warn",
                    f"{ar:.2f}" + ("" if ar <= 1.6 else ": the centre crop may cut off part of the chest")))
        B = self.B
        z = (cls_vec - B["ood_mean"]) / B["ood_scale"] - B["ood_center"]
        d2 = float((((z @ B["ood_comp"].T) ** 2) / B["ood_ev"]).sum())
        pct = float(np.searchsorted(B["ood_d2"], d2) / len(B["ood_d2"]) * 100)
        st = "pass" if d2 <= self.meta["ood_pct"]["99"] else ("warn" if d2 <= self.meta["ood_pct"]["max"] else "fail")
        msg = {"pass": f"within the range of the training images (distance at the {pct:.0f}th percentile)",
               "warn": f"unusual: farther from the training images than {pct:.0f}% of them",
               "fail": "outside the range of the training images: interpret with caution"}[st]
        out.append(("Similar to training images", st, msg))
        return out, d2

    # ---------------------------------------------------------------- prediction
    @torch.inference_mode()
    def features(self, x):
        feats = self.model.get_intermediate_layers(x, n=4, return_class_token=True)
        cls = feats[-1][1][0].numpy().astype(np.float64)
        g = self.glori([feats]).numpy()[0].astype(np.float64)
        return cls, 1 / (1 + np.exp(-g))

    def risk(self, cls):
        raw = self.P[:, 0] + self.W @ cls
        p = 1 / (1 + np.exp(-(self.P[:, 1] + self.P[:, 2] * raw)))
        return float(p[0]), float(np.percentile(p[1:], 2.5)), float(np.percentile(p[1:], 97.5))

    def findings(self, gp):
        q = self.B["glori_q"]
        rows = []
        for j, c in enumerate(self.classes):
            pct = float(np.interp(gp[j], q[:, j], np.linspace(0, 100, q.shape[0])))
            rows.append({"finding": c, "prob": float(gp[j]), "cohort_pct": pct})
        return rows

    def analyse(self, path):
        img, info = self.read(path)
        x = self.tensor(img)
        cls, gp = self.features(x)
        checks, d2 = self.qc(img, cls)
        p, lo, hi = self.risk(cls)
        cohort = self.B["cohort_risk"]
        return {"img": img, "view": self.model_view(img), "info": info, "x": x, "checks": checks,
                "risk": p, "lo": lo, "hi": hi,
                "cohort_pct": float(np.searchsorted(cohort, p) / len(cohort) * 100),
                "findings": self.findings(gp)}

    # ---------------------------------------------------------------- heatmap
    def heatmap(self, x):
        """Gradient x activation at the input of the last block, summed over channels, per patch (32 x 32)."""
        store = {}

        def hook(_m, args):
            a = args[0]
            a.retain_grad()
            store["a"] = a

        h = self.model.blocks[-1].register_forward_pre_hook(hook)
        try:
            with torch.enable_grad():
                xx = x.clone().requires_grad_(True)
                (_, cls), = self.model.get_intermediate_layers(xx, n=1, return_class_token=True)
                w = torch.from_numpy(self.W[0]).to(cls.dtype)
                (cls[0] @ w).backward()
                a = store["a"]
                rel = (a.grad * a)[0, 1 + N_REG:].sum(-1).detach().numpy()
        finally:
            h.remove()
        return rel.reshape(GRID, GRID)

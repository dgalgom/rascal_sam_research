"""Label-free smoke test of TorchXRayVision densenet121-res224-all (plan model M05).

Uses only public example images. Checks: pinned weight hash, label order,
raw-logit vs library-score relationship, embedding shape, determinism,
batch-size parity and that parameters/buffers are unchanged by inference.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import skimage.io
import torch
import torchxrayvision as xrv
from torchvision.transforms import Compose

PINNED_SHA256 = "56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_gray_uint8(path: Path) -> np.ndarray:
    img = skimage.io.imread(path)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    assert img.ndim == 2
    return img.astype(np.float32)


def main(sample_dir: str, weight_file: str) -> None:
    torch.manual_seed(0)
    report = {"torch": torch.__version__, "torchxrayvision": getattr(xrv, "__version__", "unknown")}

    report["local_weight_sha256_ok"] = sha256(Path(weight_file)) == PINNED_SHA256

    m = xrv.models.DenseNet(weights="densenet121-res224-all").eval()
    m.requires_grad_(False)
    report["weights_url"] = m.weights_url if hasattr(m, "weights_url") else None
    lib_file = Path(m.weights_filename_local) if hasattr(m, "weights_filename_local") else None
    if lib_file is not None and lib_file.exists():
        report["library_cache_sha256_matches_pinned"] = sha256(lib_file) == PINNED_SHA256
    report["pathologies"] = list(m.pathologies)
    report["n_outputs"] = len(m.pathologies)

    transform = Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])

    def prep(gray):
        arr = xrv.datasets.normalize(gray, 255)[None, ...]  # -> [-1024, 1024]
        return torch.as_tensor(transform(arr), dtype=torch.float32)

    paths = sorted(Path(sample_dir).glob("*"))
    batch = torch.stack([prep(load_gray_uint8(p)) for p in paths])
    report["images"] = [p.name for p in paths]
    report["input_shape"] = list(batch.shape)
    report["input_range"] = [float(batch.min()), float(batch.max())]

    before = state_hash(m)
    with torch.inference_mode():
        feat = torch.nn.functional.adaptive_avg_pool2d(torch.relu(m.features(batch)), 1).flatten(1)
        logits = m.classifier(feat)
        scores = m(batch)
        scores2 = m(batch)
        single = torch.cat([m(batch[i : i + 1]) for i in range(len(batch))])
    after = state_hash(m)

    report["embedding_shape"] = list(feat.shape)
    report["logits_shape"] = list(logits.shape)
    report["scores_shape"] = list(scores.shape)
    report["all_finite"] = bool(torch.isfinite(logits).all() and torch.isfinite(scores).all())
    report["deterministic_repeat_max_abs_diff"] = float((scores - scores2).abs().max())
    report["batch1_vs_batchN_max_abs_diff"] = float((scores - single).abs().max())
    report["params_buffers_unchanged"] = before == after
    report["sigmoid_logits_vs_scores_max_abs_diff"] = float((torch.sigmoid(logits) - scores).abs().max())
    report["op_threshs_set"] = getattr(m, "op_threshs", None) is not None
    report["scores_in_0_1"] = bool(((scores >= 0) & (scores <= 1)).all())
    # Per-image scores for the six labels named in the plan (public images only).
    keep = ["Pneumonia", "Edema", "Infiltration", "Consolidation", "Lung Opacity", "Effusion"]
    idx = [report["pathologies"].index(k) for k in keep]
    report["example_scores"] = {
        p.name: {k: round(float(scores[i, j]), 4) for k, j in zip(keep, idx)} for i, p in enumerate(paths)
    }
    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

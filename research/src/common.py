"""
Shared configuration and helpers for the RASCAL-SAM weight-space programming study.

All paths are centralised here so every script reads the same inputs.
The original repository is cloned (unmodified) under rascal_sam/ and its
model definition (DenseNetCXR) is imported from there, so that the model
we edit is bit-for-bit the architecture used by the original pipeline.
"""
import os
import sys
import json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The original pipeline (core_pipeline.py): in this repository it sits one level above research/;
# in the working copy it was cloned under rascal_sam/. RASCAL_REPO overrides both.
REPO = os.environ.get("RASCAL_REPO") or next(
    (p for p in (os.path.dirname(ROOT), os.path.join(ROOT, "rascal_sam"))
     if os.path.exists(os.path.join(p, "core_pipeline.py"))), os.path.dirname(ROOT))
sys.path.insert(0, REPO)

# Read-only source data (shared drive). Never written to.
SRC_DATA = os.environ.get("RASCAL_SRC_DATA", "<CDSL data root>")  # set to the local copy of the CDSL data
DISCHARGE_DIR = os.path.join(SRC_DATA, "discharge_info_cdsl")
SEG_DIR = os.path.join(SRC_DATA, "Segmented_images")
SEG_FOLDERS = {"experts": "1_Experts", "sam_bbox": "2_SAM_bboxs", "sam_mask": "3_SAM_masks"}

# Segmentation condition (Phase 2, D30): set with the SEG environment variable.
# The default "experts" reproduces every path used before Phase 2 exactly.
SEG = os.environ.get("SEG", "experts")
assert SEG in SEG_FOLDERS, f"SEG must be one of {list(SEG_FOLDERS)}"

DATA = os.path.join(ROOT, "data")          # derived data (labels, image cache); dataset_experts.csv holds all 3 paths
RUNS = os.path.join(ROOT, "runs")          # checkpoints: runs/<SEG>/fold_k/seed_N
RESULTS = os.path.join(ROOT, "results") if SEG == "experts" else os.path.join(ROOT, "results", SEG)
FIGURES = os.path.join(ROOT, "figures") if SEG == "experts" else os.path.join(ROOT, "figures", SEG)
LOGS = os.path.join(ROOT, "logs")
CACHE = os.path.join(DATA, f"cache_{SEG}_320.npy")


def seg_data(name):
    """Per-condition derived file: data/<name> for experts (legacy name), data/<stem>_<SEG><ext> otherwise."""
    if SEG == "experts":
        return os.path.join(DATA, name)
    stem, ext = os.path.splitext(name)
    return os.path.join(DATA, f"{stem}_{SEG}{ext}")


for d in (DATA, RUNS, RESULTS, os.path.join(RESULTS, "preds"), FIGURES, LOGS):
    os.makedirs(d, exist_ok=True)

IMG_SIZE = 320
OUTER_SEED = 42          # same StratifiedKFold seed as the original pipeline
DEV_FRAC = 0.20          # fraction of each outer-train fold held out as dev
TRAIN_SEED = 42          # first of the original ENSEMBLE_SEEDS


def set_threads(n=8):
    """The server has 4 sockets x 4 cores; 8 threads gave the best single-process
    throughput (16 threads was ~2x slower). OMP_NUM_THREADS=1 is set in the
    user environment, so we override it explicitly."""
    torch.set_num_threads(n)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)

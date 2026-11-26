"""
Step 01 — Decode each segmented CXR once, convert to grayscale ("L") and resize
to 320x320 exactly as the original transform does (PIL Image.convert("L") then
torchvision Resize((320,320)), bilinear + antialias). The result is stored as a
uint8 array. Because Resize is the first op of both the train and val transforms
in core_pipeline.py, applying the remaining ops (flip/rotation/ToTensor/Normalize)
on the cached 320x320 PIL image is numerically identical to the original pipeline,
while avoiding re-decoding ~2800x2300 JPEGs every epoch (CPU-only server).
"""
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from multiprocessing import Pool

from common import DATA, IMG_SIZE, SEG as _SEG_ENV

SEG = sys.argv[1] if len(sys.argv) > 1 else _SEG_ENV
resize = transforms.Resize((IMG_SIZE, IMG_SIZE))


def load(p):
    return np.asarray(resize(Image.open(p).convert("L")), dtype=np.uint8)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    with Pool(8) as pool:
        arr = pool.map(load, df[f"path_{SEG}"].tolist(), chunksize=8)
    arr = np.stack(arr)
    np.save(os.path.join(DATA, f"cache_{SEG}_{IMG_SIZE}.npy"), arr)
    print(SEG, arr.shape, arr.dtype, arr.mean())

"""
Step 01b — Per-image lung-region statistics and segmentation geometry for one condition
(Phase 2, D30). Label-free; used by s05/s08/s09–s13 for failed-segmentation flags and
shortcut (leakage) metrics.

  image_intensity_stats[_<SEG>].npy  (N, 3): mean and SD of pixels > 10 inside the segmented
                                     region, and the fraction of the 320×320 image that is > 10
                                     (non-zero fraction; < 0.05 = failed segmentation, D17b/D19)
  segmentation_geometry[_<SEG>].csv  idx, n_regions (connected components of pixels > 0, ≥ 500 px),
                                     aspect_w_over_h of the non-zero bounding extent, single_lung
                                     (1 region and aspect < 0.6)

The expert files were made before this script existed (D17), by a slightly different route.
Against them (--check): failed-segmentation and single-lung flags agree for 100% of images,
n_regions for 99.8%; mean/SD agree to a median of 0.03/0.05 grey levels (99th pct 1.0/2.1;
the legacy file has NaN for the 11 all-black images where this script gives 0). The expert
files are therefore left unchanged and this script writes only the non-expert conditions.
Usage: SEG=sam_bbox python s01b_image_stats.py   |   python s01b_image_stats.py --check
"""
import sys
import numpy as np
import pandas as pd
from scipy import ndimage

from common import SEG, CACHE, seg_data

THR_STATS, MIN_REGION = 10, 500


def compute(cache):
    n = len(cache)
    st = np.zeros((n, 3))
    nreg, ar = np.zeros(n, int), np.full(n, np.nan)
    for i in range(n):
        a = cache[i].astype(np.float64)
        m = a > THR_STATS
        if m.any():
            st[i] = a[m].mean(), a[m].std(), m.mean()
        nz = a > 0
        lab, k = ndimage.label(nz)
        if k:
            sz = ndimage.sum(nz, lab, range(1, k + 1))
            nreg[i] = int((np.asarray(sz) > MIN_REGION).sum())
            r, c = np.where(nz.any(1))[0], np.where(nz.any(0))[0]
            ar[i] = (np.ptp(c) + 1) / (np.ptp(r) + 1)
    geo = pd.DataFrame({"idx": np.arange(n), "n_regions": nreg, "aspect_w_over_h": ar,
                        "single_lung": (nreg == 1) & (ar < 0.6)})
    return st, geo


if __name__ == "__main__":
    cache = np.load(CACHE, mmap_mode="r")
    st, geo = compute(cache)
    if "--check" in sys.argv:
        assert SEG == "experts"
        st0 = np.load(seg_data("image_intensity_stats.npy"))
        g0 = pd.read_csv(seg_data("segmentation_geometry.csv"))
        print("max |Δ| mean, SD, fraction:", np.abs(st - st0).max(0).round(4))
        print("failed flag agreement:", ((st[:, 2] < 0.05) == (st0[:, 2] < 0.05)).mean())
        print("n_regions agreement:", (geo.n_regions.values == g0.n_regions.values).mean(),
              "| single_lung agreement:", (geo.single_lung.values == g0.single_lung.values).mean())
        sys.exit(0)
    assert SEG != "experts", "expert files are the D17 originals; use --check"
    np.save(seg_data("image_intensity_stats.npy"), st)
    geo.to_csv(seg_data("segmentation_geometry.csv"), index=False)
    print(SEG, "failed (<0.05 non-zero):", int((st[:, 2] < 0.05).sum()),
          "| n_regions:", geo.n_regions.value_counts().sort_index().to_dict(),
          "| single_lung:", int(geo.single_lung.sum()))

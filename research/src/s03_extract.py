"""
Step 03 — For each trained fold:
  * select the single checkpoint to be "programmed" (best dev BalAcc@0.5, the
    original selection criterion; ties broken by dev AUC),
  * rebuild the original-style 10-checkpoint prediction ensemble (baseline A),
  * extract pooled 1024-d features + logits of the selected checkpoint for all
    images (baseline B and input for head-level weight edits).
Also (mode "pre"): run the pretrained MIMIC-CXR model zero-shot, canonical
torchxrayvision usage (224 px, [-1024,1024], ReLU+pool), giving 13 named
pathology logits per image (no mortality training at all).

Usage: python s03_extract.py pre | <fold> [<fold> ...]
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import DATA, RUNS, RESULTS, IMG_SIZE, TRAIN_SEED, set_threads, save_json, CACHE
from wsp_lib import load_finetuned, forward_pooled

from common import SEG


def run_dir(fold):
    return os.path.join(RUNS, SEG, f"fold_{fold}", f"seed_{TRAIN_SEED}")


def select_and_extract(fold, df, cache):
    rd = run_dir(fold)
    h = pd.read_csv(os.path.join(rd, "history.csv"))
    best = h.sort_values(["dev_balacc@0.5", "dev_auc"], ascending=False).iloc[0]
    best_epoch = int(best["epoch"])
    dev_ens = np.mean([np.load(os.path.join(rd, f"dev_probs_e{e:02d}.npy")) for e in h["epoch"]], 0)
    test_ens = np.mean([np.load(os.path.join(rd, f"test_probs_e{e:02d}.npy")) for e in h["epoch"]], 0)
    model = load_finetuned(os.path.join(rd, f"epoch_{best_epoch:02d}.pt"))
    feats, logits = forward_pooled(model, cache, np.arange(len(df)))
    np.savez_compressed(os.path.join(rd, "best_features_all.npz"), feats=feats, logits=logits,
                        best_epoch=best_epoch, dev_ens=dev_ens, test_ens=test_ens)
    save_json({"fold": fold, "best_epoch": best_epoch, "dev_balacc": best["dev_balacc@0.5"],
               "dev_auc": best["dev_auc"]}, os.path.join(rd, "selection.json"))
    print(f"fold {fold}: best epoch {best_epoch} dev BalAcc {best['dev_balacc@0.5']:.3f} AUC {best['dev_auc']:.3f}")


@torch.no_grad()
def pretrained_zero_shot(df, cache):
    import torchxrayvision as xrv
    from torchvision import transforms
    m = xrv.models.DenseNet(weights="densenet121-res224-mimic_ch").eval()
    rs = transforms.Resize((224, 224))
    out, feats = [], []
    for s in range(0, len(df), 16):
        x = np.stack([np.asarray(rs(Image.fromarray(a, "L")), np.float32) for a in cache[s:s + 16]])
        x = torch.from_numpy(xrv.datasets.normalize(x, 255)).unsqueeze(1)   # [-1024,1024]
        f = m.features2(x)
        feats.append(f.numpy())
        out.append(m.classifier(f).numpy())
    out, feats = np.concatenate(out), np.concatenate(feats)
    names = list(m.pathologies)
    keep = [i for i, n in enumerate(names) if n]
    np.savez_compressed(os.path.join(DATA, "pretrained_zero_shot.npz"), logits=out[:, keep],
                        names=np.array([names[i] for i in keep]), feats=feats)
    print("zero-shot pathology logits", out[:, keep].shape)


if __name__ == "__main__":
    set_threads(int(os.environ.get("NTHREADS", 4)))
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    cache = np.load(CACHE)
    for a in sys.argv[1:]:
        if a == "pre":
            pretrained_zero_shot(df, cache)
        else:
            select_and_extract(int(a), df, cache)

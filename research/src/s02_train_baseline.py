"""
Step 02 — Fine-tune the baseline DenseNet121 (MIMIC-CXR, torchxrayvision) for
30-day mortality, reproducing core_pipeline.train_model_with_checkpoints with a
clean evaluation protocol.

Identical to the original:
  model (DenseNetCXR, dropout 0.1, full fine-tuning), 320x320 input,
  augmentations (RandomHorizontalFlip, RandomRotation(10)), Normalize([0.5],[0.5]),
  BCEWithLogitsLoss(pos_weight = n_neg/n_pos), log-odds bias init,
  Adam lr=1e-4, batch size 8, 10 epochs, per-epoch checkpoint scored by BalAcc@0.5.

Deliberate differences (see DECISION_LOG.md):
  * Training uses the outer-train part minus a 20% stratified dev split.
  * Checkpoints are scored on dev, never on the outer test fold.
  * Seed 42 first (the network that WSP edits); seeds 123 and 7 (the other two original
    ENSEMBLE_SEEDS) added in Phase 1b via --seed (DECISION_LOG D23).
  * Dev and test probabilities of every epoch checkpoint are saved so the
    10-checkpoint prediction ensemble can be rebuilt without re-inference.

Usage: python s02_train_baseline.py [--seed N] [--input-std] <fold> [<fold> ...]   (default seed 42)
  --input-std  non-WSP comparator for E6a (D25): masked per-image standardisation of the lung box,
               mapped to train-population averages, applied to train/dev/test inputs; runs are
               saved under seed_<N>_inputstd.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score

from common import DATA, RUNS, IMG_SIZE, TRAIN_SEED, set_threads, save_json, CACHE, SEG
from core_pipeline import DenseNetCXR, set_seed, _balanced_accuracy, predict_from_model

TRAIN_TF = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
                               transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
EVAL_TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


class CachedDataset(Dataset):
    def __init__(self, arr, labels, tf, input_std=None):
        self.arr, self.labels, self.tf, self.input_std = arr, np.asarray(labels), tf, input_std

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.tf(Image.fromarray(self.arr[i], mode="L"))
        if self.input_std is not None:                        # E6a preprocessing (mask = non-black pixels)
            mu_t, sd_t = self.input_std
            m = x > -1 + 1e-3
            if m.sum() > 100:
                v = x[m]
                x = x.clone()
                x[m] = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-3) * sd_t + mu_t
        return x, int(self.labels[i])


def loaders(df, cache, fold, batch_size=8, input_std=None):
    role = df[f"role_f{fold}"].values
    out = {}
    for r in ("train", "dev", "test"):
        idx = np.where(role == r)[0]
        tf = TRAIN_TF if r == "train" else EVAL_TF
        out[r] = (idx, DataLoader(CachedDataset(cache[idx], df["label"].values[idx], tf, input_std),
                                  batch_size=batch_size, shuffle=(r == "train")))
    return out


def train_fold(fold, df, cache, epochs=10, lr=1e-4, seg=None, seed=TRAIN_SEED, input_std=False):
    seg = seg or SEG
    out_dir = os.path.join(RUNS, seg, f"fold_{fold}", f"seed_{seed}" + ("_inputstd" if input_std else ""))
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cpu")
    set_seed(42)
    pop = None
    if input_std:
        from p3_lib import input_population_stats
        pop = input_population_stats(cache, np.where(df[f"role_f{fold}"].values == "train")[0])
    L = loaders(df, cache, fold, input_std=pop)
    set_seed(seed)
    model = DenseNetCXR(layers_not_trainable=0, dropout=0.1).to(device)

    labels = df["label"].values[L["train"][0]]
    n_pos, n_neg = labels.sum(), len(labels) - labels.sum()
    pos_weight = torch.tensor(n_neg / n_pos)
    p = n_pos / (n_pos + n_neg)
    model.classifier.bias.data = torch.tensor([np.log(p / (1 - p))]).float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y in L["train"][1]:
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(1), y.float())
            loss.backward()
            optimizer.step()
            running += loss.item()
        dev_p, dev_y = predict_from_model(model, L["dev"][1], device)
        test_p, test_y = predict_from_model(model, L["test"][1], device)
        rec = {"epoch": epoch + 1, "loss": running / len(L["train"][1]),
               "dev_balacc@0.5": _balanced_accuracy(dev_y, dev_p, 0.5),
               "dev_auc": roc_auc_score(dev_y, dev_p),
               "test_auc_(not used for selection)": roc_auc_score(test_y, test_p),
               "sec": time.time() - t0}
        history.append(rec)
        torch.save(model.state_dict(), os.path.join(out_dir, f"epoch_{epoch+1:02d}.pt"))
        np.save(os.path.join(out_dir, f"dev_probs_e{epoch+1:02d}.npy"), dev_p)
        np.save(os.path.join(out_dir, f"test_probs_e{epoch+1:02d}.npy"), test_p)
        print(f"[fold {fold} seed {seed}] " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in rec.items()), flush=True)
    np.save(os.path.join(out_dir, "dev_idx.npy"), L["dev"][0])
    np.save(os.path.join(out_dir, "test_idx.npy"), L["test"][0])
    np.save(os.path.join(out_dir, "train_idx.npy"), L["train"][0])
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    save_json({"fold": fold, "seed": seed, "input_std": pop, "n_train": int(len(labels)), "n_pos_train": int(n_pos),
               "pos_weight": float(pos_weight), "init_bias": float(np.log(p / (1 - p)))},
              os.path.join(out_dir, "train_meta.json"))


if __name__ == "__main__":
    set_threads(8)
    df = pd.read_csv(os.path.join(DATA, "dataset_experts.csv"))
    cache = np.load(CACHE)
    args = sys.argv[1:]
    seed = TRAIN_SEED
    if args and args[0] == "--seed":
        seed, args = int(args[1]), args[2:]
    input_std = "--input-std" in args
    args = [a for a in args if a != "--input-std"]
    sub = f"seed_{seed}" + ("_inputstd" if input_std else "")
    for f in args:
        if os.path.exists(os.path.join(RUNS, SEG, f"fold_{f}", sub, "history.csv")):
            print(f"[fold {f} seed {seed}] already trained, skipping", flush=True)
            continue
        train_fold(int(f), df, cache, seed=seed, input_std=input_std)

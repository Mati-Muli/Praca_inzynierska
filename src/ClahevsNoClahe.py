import os
import sys
import copy
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import config PRZED open_clip, żeby poprawnie ustawić HF_HOME
from src.config import (
    IS_COLAB, REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
    CKPT_DIR, PROBE_LABELS,
)
try:
    from TOKEN import HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN
except ImportError:
    pass

import numpy as np
import torch
import torch.nn as nn
import open_clip
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.dataset import DatasetLoad
from src.bridge import LinearProbe, pool_features, NUM_CLASSES

BIOMEDCLIP_HUB = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'

DISPLAY_NAME = {
    "effusion": "Pleural effusion",
}

EPOCHS = 150
PROBE_LR = 1e-3
WEIGHT_DECAY = 1e-2
MAX_POS_WEIGHT = 20


def load_biomedclip(dev):
    model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_HUB)
    trunk = model.visual.trunk
    del model
    for p in trunk.parameters():
        p.requires_grad = False
    return trunk.to(dev).eval()


@torch.no_grad()
def extract_features(trunk, ds, dev, workers, desc):
    feats, labels = [], []
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers)
    for images, _, y, _ in tqdm(loader, desc=desc):
        tokens = trunk.forward_features(images.to(dev))
        pooled = pool_features(tokens)
        feats.append(pooled.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def train_and_eval_probe(Xtr, Ytr, Xva, Yva, seed=0, epochs=EPOCHS, lr=PROBE_LR, wd=WEIGHT_DECAY):
    torch.manual_seed(seed)
    probe = LinearProbe(Xtr.shape[1], Ytr.shape[1])
    probe.mu.copy_(Xtr.mean(0))
    probe.sd.copy_(Xtr.std(0) + 1e-6)

    pos = Ytr.mean(0).clamp(min=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos).clamp(max=MAX_POS_WEIGHT))
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)

    best_val = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(probe.state_dict())

    for epoch in range(1, epochs + 1):
        probe.train()
        optimizer.zero_grad()
        loss = loss_fn(probe(Xtr), Ytr)
        loss.backward()
        optimizer.step()

        probe.eval()
        with torch.no_grad():
            val_loss = loss_fn(probe(Xva), Yva).item()

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(probe.state_dict())

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(probe(Xva)).numpy()

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "val_probs": val_probs,
    }


def compute_metrics(Y, probs):
    aucs, counts = [], []
    for i in range(len(PROBE_LABELS)):
        n_pos = int(Y[:, i].sum())
        counts.append(n_pos)
        if 0 < n_pos < len(Y):
            aucs.append(roc_auc_score(Y[:, i], probs[:, i]))
        else:
            aucs.append(np.nan)

    valid_idx = [i for i, a in enumerate(aucs) if not np.isnan(a)]
    macro = float(np.mean([aucs[i] for i in valid_idx])) if valid_idx else np.nan

    total_pos = sum(counts[i] for i in valid_idx)
    weighted = (
        float(sum(aucs[i] * counts[i] for i in valid_idx) / total_pos)
        if total_pos > 0 else np.nan
    )

    large_idx = [i for i in valid_idx if counts[i] >= 20]
    macro_large = float(np.mean([aucs[i] for i in large_idx])) if large_idx else np.nan

    return aucs, counts, macro, weighted, macro_large


def print_comparison(title, Y, probs_clahe, probs_noclahe):
    auc_c, counts, macro_c, weighted_c, large_c = compute_metrics(Y, probs_clahe)
    auc_n, _, macro_n, weighted_n, large_n = compute_metrics(Y, probs_noclahe)

    print(f"\n{'=' * 78}")
    print(f"{title} (N = {len(Y)} zdjęć)")
    print(f"{'=' * 78}")
    print(f"{'PATOLOGIA':<18} | {'n':>4} | {'CLAHE':>10} | {'Bez CLAHE':>9} | {'Δ (C - bez)':>13}")
    print("-" * 78)
    for label, n_pos, c, n in zip(PROBE_LABELS, counts, auc_c, auc_n):
        name = DISPLAY_NAME.get(label, label.capitalize())
        if np.isnan(c) or np.isnan(n):
            print(f"{name:<18} | {n_pos:>4} | {'N/A':>10} | {'N/A':>9} | {'N/A':>13}")
        else:
            print(f"{name:<18} | {n_pos:>4} | {c:>10.4f} | {n:>9.4f} | {(c - n):>+13.4f}")
    print("-" * 78)
    print(f"{'MACRO (12 klas)':<18} | {'':>4} | {macro_c:>10.4f} | {macro_n:>9.4f} | {(macro_c - macro_n):>+13.4f}")
    print(f"{'WEIGHTED ROC AUC':<18} | {'':>4} | {weighted_c:>10.4f} | {weighted_n:>9.4f} | {(weighted_c - weighted_n):>+13.4f}")
    print(f"{'MACRO (n >= 20)':<18} | {'':>4} | {large_c:>10.4f} | {large_n:>9.4f} | {(large_c - large_n):>+13.4f}")
    print(f"{'=' * 78}")
    return auc_c, auc_n, counts, macro_c, macro_n


def save_chart(auc_c, auc_n, macro_c, macro_n, out_path):
    labels = [DISPLAY_NAME.get(l, l.capitalize()) for l in PROBE_LABELS] + ["MACRO"]
    vals_c = [0.0 if np.isnan(v) else v for v in auc_c] + [macro_c]
    vals_n = [0.0 if np.isnan(v) else v for v in auc_n] + [macro_n]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, vals_c, width=w, label="Z CLAHE", color="#2b6cb0")
    ax.bar(x + w / 2, vals_n, width=w, label="Bez CLAHE", color="#ed8936")

    ax.set_ylabel("ROC AUC")
    ax.set_title("E2: Wpływ preprocessingu CLAHE — Linear Probing (zbiór val)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0.4, 1.02)
    ax.axhline(0.5, color="red", linestyle=":", linewidth=1, alpha=0.6)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    assert NUM_CLASSES == len(PROBE_LABELS)
    os.makedirs(CKPT_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = 2 if IS_COLAB else 0

    print(f"Dane: {REPORTS_CSV} | Urządzenie: {dev}")
    trunk = load_biomedclip(dev)

    results = {}
    y_val_ref = None

    for use_clahe in (True, False):
        tag = "clahe" if use_clahe else "noclahe"
        print(f"\n--- Ekstrakcja cech i trening Linear Probe: CLAHE={use_clahe} ---")
        feats = {}
        for split in ("train", "val"):
            ds = DatasetLoad(
                REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
                split=split, is_training=False, use_clahe=use_clahe,
                balance=False, return_meta=True,
            )
            feats[split] = extract_features(trunk, ds, dev, workers, desc=f"{tag}/{split}")

        Xtr, Ytr = feats["train"]
        Xva, Yva = feats["val"]
        y_val_ref = Yva.numpy()

        res = train_and_eval_probe(Xtr, Ytr, Xva, Yva, seed=args.seed, epochs=args.epochs)
        results[tag] = res
        print(
            f"[{tag}] Najlepsza epoka: {res['best_epoch']}/{args.epochs} | "
            f"Best Val Loss: {res['best_val_loss']:.4f}"
        )

    del trunk
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    auc_c_val, auc_n_val, _, macro_c_val, macro_n_val = print_comparison(
        "E2 — Zbiór walidacyjny (val)",
        y_val_ref,
        results["clahe"]["val_probs"],
        results["noclahe"]["val_probs"],
    )

    save_chart(
        auc_c_val, auc_n_val, macro_c_val, macro_n_val,
        out_path=os.path.join(CKPT_DIR, "exp2_clahe_val.png"),
    )


if __name__ == "__main__":
    main()
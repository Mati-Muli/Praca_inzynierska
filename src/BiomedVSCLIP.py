import os
import sys
import copy
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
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
from transformers import CLIPVisionModel
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.dataset import DatasetLoad
from src.bridge import LinearProbe, pool_features, NUM_CLASSES

BIOMEDCLIP_HUB = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
OPENAI_CLIP_HUB = 'openai/clip-vit-base-patch16'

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


def load_openai_clip(dev):
    vision = CLIPVisionModel.from_pretrained(OPENAI_CLIP_HUB)
    for p in vision.parameters():
        p.requires_grad = False
    return vision.to(dev).eval()


@torch.no_grad()
def extract_features(encoder, encoder_type, ds, dev, workers, desc):
    feats, labels = [], []
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers)
    for images, _, y, _ in tqdm(loader, desc=desc):
        images = images.to(dev)
        if encoder_type == "biomedclip":
            tokens = encoder.forward_features(images)
            pooled = pool_features(tokens)
        else:
            out = encoder(pixel_values=images)
            cls_tok = out.pooler_output
            patch_mean = out.last_hidden_state[:, 1:].mean(dim=1)
            pooled = torch.cat([cls_tok, patch_mean], dim=-1)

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


def print_comparison(title, Y, probs_bio, probs_clip):
    auc_b, counts, macro_b, weighted_b, large_b = compute_metrics(Y, probs_bio)
    auc_c, _, macro_c, weighted_c, large_c = compute_metrics(Y, probs_clip)

    print(f"\n{'=' * 78}")
    print(f"{title} (N = {len(Y)} zdjęć)")
    print(f"{'=' * 78}")
    print(f"{'PATOLOGIA':<18} | {'n':>4} | {'BiomedCLIP':>10} | {'CLIP':>8} | {'Δ (Bio - CLIP)':>14}")
    print("-" * 78)
    for label, n_pos, b, c in zip(PROBE_LABELS, counts, auc_b, auc_c):
        if np.isnan(b) or np.isnan(c):
            print(f"{label:<18} | {n_pos:>4} | {'N/A':>10} | {'N/A':>8} | {'N/A':>14}")
        else:
            print(f"{label:<18} | {n_pos:>4} | {b:>10.4f} | {c:>8.4f} | {(b - c):>+14.4f}")
    print("-" * 78)
    print(f"{'MACRO (12 klas)':<18} | {'':>4} | {macro_b:>10.4f} | {macro_c:>8.4f} | {(macro_b - macro_c):>+14.4f}")
    print(f"{'WEIGHTED ROC AUC':<18} | {'':>4} | {weighted_b:>10.4f} | {weighted_c:>8.4f} | {(weighted_b - weighted_c):>+14.4f}")
    print(f"{'MACRO (n >= 20)':<18} | {'':>4} | {large_b:>10.4f} | {large_c:>8.4f} | {(large_b - large_c):>+14.4f}")
    print(f"{'=' * 78}")
    return auc_b, auc_c, counts, macro_b, macro_c


def save_chart(auc_b, auc_c, macro_b, macro_c, out_path):
    labels = [l.capitalize() for l in PROBE_LABELS] + ["MACRO"]
    vals_b = [0.0 if np.isnan(v) else v for v in auc_b] + [macro_b]
    vals_c = [0.0 if np.isnan(v) else v for v in auc_c] + [macro_c]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, vals_b, width=w, label="BiomedCLIP (ViT-B/16)", color="#2b6cb0")
    ax.bar(x + w / 2, vals_c, width=w, label="OpenAI CLIP (ViT-B/16)", color="#ed8936")

    ax.set_ylabel("ROC AUC")
    ax.set_title("E3: Porównanie enkoderów BiomedCLIP vs CLIP — Linear Probing (zbiór val)")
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
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    assert NUM_CLASSES == len(PROBE_LABELS)
    os.makedirs(CKPT_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = 2 if IS_COLAB else 0
    suffix = "_noclahe" if args.no_clahe else ""

    print(f"Dane: {REPORTS_CSV} | CLAHE: {not args.no_clahe} | Urządzenie: {dev}")

    datasets = {
        split: DatasetLoad(
            REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
            split=split, is_training=False, use_clahe=not args.no_clahe,
            balance=False, return_meta=True,
        )
        for split in ("train", "val")
    }

    results = {}
    y_val_ref = None

    for enc_name, loader_fn in (("biomedclip", load_biomedclip), ("clip", load_openai_clip)):
        print(f"\n--- Ekstrakcja cech i trening Linear Probe: {enc_name.upper()} ---")
        encoder = loader_fn(dev)
        feats = {
            split: extract_features(encoder, enc_name, datasets[split], dev, workers, desc=f"{enc_name}/{split}")
            for split in ("train", "val")
        }
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        Xtr, Ytr = feats["train"]
        Xva, Yva = feats["val"]
        y_val_ref = Yva.numpy()

        res = train_and_eval_probe(Xtr, Ytr, Xva, Yva, seed=args.seed, epochs=args.epochs)
        results[enc_name] = res
        print(
            f"[{enc_name}] Najlepsza epoka: {res['best_epoch']}/{args.epochs} | "
            f"Best Val Loss: {res['best_val_loss']:.4f}"
        )

    auc_b_val, auc_c_val, _, macro_b_val, macro_c_val = print_comparison(
        "E3 — Zbiór walidacyjny (val)",
        y_val_ref,
        results["biomedclip"]["val_probs"],
        results["clip"]["val_probs"],
    )

    save_chart(
        auc_b_val, auc_c_val, macro_b_val, macro_c_val,
        out_path=os.path.join(CKPT_DIR, f"exp3_encoder_val{suffix}.png"),
    )


if __name__ == "__main__":
    main()
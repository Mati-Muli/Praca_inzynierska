import os
os.environ["HF_HOME"] = "E:/huggingface_cache"
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import open_clip
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from tqdm import tqdm
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import DatasetLoad, PROBE_LABELS
from src.bridge import LinearProbe, pool_features, NUM_CLASSES

REPORTS_CSV = "E:/Praca_inzynierska/data/indiana_reports.csv"
PROJECTIONS_CSV = "E:/Praca_inzynierska/data/indiana_projections.csv"
IMAGES_DIR = "E:/Praca_inzynierska/data/images/images_normalized"

CKPT_DIR = "E:/Praca_inzynierska/checkpoints"

EPOCHS = 300
PROBE_LR = 1e-3
WEIGHT_DECAY_ADAM = 1e-2
MAX_POS_WEIGHT = 20
N_FOLDS = 5


def load_trunk(dev):
    model, _, _ = open_clip.create_model_and_transforms(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    trunk = model.visual.trunk
    del model
    for p in trunk.parameters():
        p.requires_grad = False
    return trunk.to(dev).eval()


@torch.no_grad()
def extract(trunk, ds, dev):
    feats, labels = [], []
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    for images, _, y, _ in tqdm(loader, desc="Cechy"):
        feats.append(pool_features(trunk.forward_features(images.to(dev))).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def init_probe(X, Y, seed):
    torch.manual_seed(seed)
    probe = LinearProbe(X.shape[1], Y.shape[1])
    probe.mu.copy_(X.mean(0))
    probe.sd.copy_(X.std(0) + 1e-6)
    pos = Y.mean(0).clamp(min=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos).clamp(max=MAX_POS_WEIGHT))
    return probe, loss_fn


def fit(X, Y, seed, epochs, lr, wd):
    probe, loss_fn = init_probe(X, Y, seed)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(probe(X), Y).backward()
        optimizer.step()
    return probe


def predict(probe, X):
    with torch.no_grad():
        return torch.sigmoid(probe(X)).numpy()


def oof_predict(X, Y, groups, args):
    oof = np.zeros(Y.shape, dtype=np.float32)
    for tr, va in GroupKFold(n_splits=N_FOLDS).split(X, groups=groups):
        probe = fit(X[tr], Y[tr], args.seed, args.epochs, args.lr, args.wd)
        oof[va] = predict(probe, X[va])
    return oof


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=PROBE_LR)
    parser.add_argument("--wd", type=float, default=WEIGHT_DECAY_ADAM)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_clahe", action="store_true")
    args = parser.parse_args()

    assert NUM_CLASSES == len(PROBE_LABELS), "NUM_CLASSES w bridge.py musi równać się liczbie etykiet"
    suffix = "_noclahe" if args.no_clahe else ""
    probe_path = os.path.join(CKPT_DIR, f"wagi_probe{suffix}.pt")
    probs_path = os.path.join(CKPT_DIR, f"probe_probs{suffix}.pt")

    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"\n{'=' * 50}\nSTART TRENINGU | LINEAR PROBE | CLAHE: {not args.no_clahe}\n{'=' * 50}\n")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = {s: DatasetLoad(REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR, split=s, is_training=False,
                         use_clahe=not args.no_clahe, balance=False, return_meta=True)
          for s in ("train", "val", "test")}

    trunk = load_trunk(dev)
    feats = {s: extract(trunk, ds[s], dev) for s in ds}
    del trunk
    torch.cuda.empty_cache()

    Xtr, Ytr = feats["train"]
    Xva, Yva = feats["val"]

    probe, loss_fn = init_probe(Xtr, Ytr, args.seed)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.wd)

    best_val = float("inf")
    best_epoch = args.epochs
    train_losses = []
    val_losses = []
    finished = False

    print("\nRozpoczęcie trenowania.")

    try:
        bar = tqdm(range(args.epochs), desc="Trenowanie")
        for epoch in bar:
            probe.train()
            optimizer.zero_grad()
            loss = loss_fn(probe(Xtr), Ytr)
            loss.backward()
            optimizer.step()

            probe.eval()
            with torch.no_grad():
                val_loss = loss_fn(probe(Xva), Yva).item()

            train_losses.append(loss.item())
            val_losses.append(val_loss)
            bar.set_postfix({"Train": f"{loss.item():.4f}", "Val": f"{val_loss:.4f}"})

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch + 1
                torch.save(probe.state_dict(), probe_path)
        finished = True

    except KeyboardInterrupt:
        print("\nPrzerwano ręcznie.")
    finally:
        if len(train_losses) > 0:
            plt.figure(figsize=(10, 6))
            epochs_range = range(1, len(train_losses) + 1)

            plt.plot(epochs_range, train_losses, label='Train Loss', color='blue')
            plt.plot(epochs_range, val_losses, label='Validation Loss', color='red')
            plt.axvline(best_epoch, color='gray', linestyle=':', label=f'Najlepsza epoka ({best_epoch})')

            plt.title(f'Wykres procesu uczenia - Linear Probe{suffix}')
            plt.xlabel('Epoka')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)

            plot_path = os.path.join(CKPT_DIR, f"loss_curve_probe{suffix}.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"\nZapisano wykres uczenia do: {plot_path}")
            plt.close()

    if not finished:
        return

    print(f"\nNajlepszy val loss = {best_val:.4f} w epoce {best_epoch}/{args.epochs}. Wagi zapisano: {probe_path}")
    probe.load_state_dict(torch.load(probe_path, weights_only=True))
    probe.eval()

    print("\nLiczenie predykcji dla zbioru treningowego.")
    oof_args = argparse.Namespace(seed=args.seed, epochs=best_epoch, lr=args.lr, wd=args.wd)
    preds = {
        "train": oof_predict(Xtr, Ytr, ds["train"].file["uid"].values, oof_args),
        "val": predict(probe, Xva),
        "test": predict(probe, feats["test"][0]),
    }

    cache = {fn: torch.tensor(p, dtype=torch.float32)
             for s in preds for fn, p in zip(ds[s].file["filename"], preds[s])}
    torch.save(cache, probs_path)
    print(f"Zapisano predykcje probe'a ({len(cache)} zdjęć) do: {probs_path}")


if __name__ == "__main__":
    train()
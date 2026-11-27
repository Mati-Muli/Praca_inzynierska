import os
import sys
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import config PRZED open_clip, żeby ustawić HF_HOME na E:/huggingface_cache
from src.config import (
    IS_COLAB, REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
    PROBE_LABELS, ZS_NAME,
)
try:
    from TOKEN import HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN
except ImportError:
    pass

import torch
import numpy as np
import open_clip
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.dataset import DatasetLoad

# Wyłącznie 7 wskazanych klas (nazwy kluczy zgodne z PROBE_LABELS w src/config.py)
TARGET_CLASSES = [
    "cardiomegaly",
    "atelectasis",
    "opacity",
    "consolidation",
    "edema",
    "effusion",
    "granuloma",
]

DISPLAY_NAME = {
    "effusion": "Pleural effusion",
}

POS_TEMPLATES = [
    "chest x-ray showing {}",
    "frontal chest radiograph with {}",
    "x-ray image demonstrating {}",
]

NEG_TEMPLATES = [
    "normal chest x-ray",
    "frontal chest radiograph without abnormality",
    "x-ray image of healthy lungs",
]

MODEL_HUB = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'


@torch.no_grad()
def encode_ensemble(model, tokenizer, texts, device):
    tokens = tokenizer(texts, context_length=256).to(device)
    feats = model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    mean_feat = feats.mean(dim=0)
    return mean_feat / mean_feat.norm(dim=-1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    target_indices = [PROBE_LABELS.index(c) for c in TARGET_CLASSES]

    print(f"Dane CSV: {REPORTS_CSV} | Split: {args.split} | CLAHE: {not args.no_clahe}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, _, _ = open_clip.create_model_and_transforms(MODEL_HUB)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(MODEL_HUB)

    neg_feat = encode_ensemble(model, tokenizer, NEG_TEMPLATES, device)
    pos_feats = torch.stack([
        encode_ensemble(
            model,
            tokenizer,
            [t.format(ZS_NAME.get(label, label)) for t in POS_TEMPLATES],
            device,
        )
        for label in TARGET_CLASSES
    ])

    dataset = DatasetLoad(
        REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
        split=args.split, is_training=False, balance=False,
        use_clahe=not args.no_clahe, return_meta=True,
    )
    workers = 2 if IS_COLAB else 0
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=workers)

    y_true, y_scores = [], []
    with torch.no_grad():
        for images, _, labels, _ in tqdm(loader, desc="E1 Zero-Shot (7 klas)"):
            img_feats = model.encode_image(images.to(device))
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

            pos_sim = img_feats @ pos_feats.T
            neg_sim = (img_feats @ neg_feat).unsqueeze(1).expand_as(pos_sim)
            logits = 100.0 * torch.stack([neg_sim, pos_sim], dim=-1)
            probs = logits.softmax(dim=-1)[..., 1]

            y_scores.append(probs.cpu().numpy())
            y_true.append(labels[:, target_indices].numpy())

    y_true = np.vstack(y_true)
    y_scores = np.vstack(y_scores)

    aucs = []
    print("-" * 60)
    print(f"{'PATOLOGIA':<18} | {'ROC AUC':>8} | {'PRZYPADKI':>9}")
    print("-" * 60)
    for i, label in enumerate(TARGET_CLASSES):
        name = DISPLAY_NAME.get(label, label.capitalize())
        cases = int(y_true[:, i].sum())
        if 0 < cases < len(y_true):
            auc = roc_auc_score(y_true[:, i], y_scores[:, i])
            aucs.append(auc)
            print(f"{name:<18} | {auc:>8.4f} | {cases:>9}")
        else:
            print(f"{name:<18} | {'N/A':>8} | {cases:>9}")
    print("-" * 60)
    if aucs:
        print(f"{'MACRO ROC AUC':<18} | {np.mean(aucs):>8.4f} | (N={len(y_true)} zdjęć)")
    print("-" * 60)


if __name__ == "__main__":
    main()
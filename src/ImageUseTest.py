import os
import sys
import math
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import (
    REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR, CKPT_DIR, PROMPT,
)
try:
    from TOKEN import HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN
except ImportError:
    HF_TOKEN = None

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from src.dataset import DatasetLoad
from src.bridge import MedicalVLM

USE_PROBE = False
USE_LORA = True

MLP_FILE = os.path.join(CKPT_DIR, "wagi_mlp.pt")
LORA_FILE = os.path.join(CKPT_DIR, "lora_adaptery")
HINT_FILE = os.path.join(CKPT_DIR, "wagi_hint_probe.pt")
PROBE_FILE = os.path.join(CKPT_DIR, "wagi_probe.pt")

MAX_LEN = 384
MAX_SAMPLES = None

VARIANTS = [
    "Oryginał",
    "Inny pacjent",
    "Pusty (zera)",
    "Szum Gaussa",
]


@torch.no_grad()
def sample_loss(model, img, input_ids, attention_mask, labels, device):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(img, input_ids, attention_mask)
        p = model.prefix_len
        ignore = torch.full((1, model.num_visual), -100, dtype=labels.dtype, device=device)
        full_labels = torch.cat([labels[:, :p], ignore, labels[:, p:]], dim=1)

        logits = out.logits[:, :-1].float()
        targets = full_labels[:, 1:]
        if not (targets != -100).any():
            return float("nan")
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        ).item()


def other_patient_idx(df, idx):
    n = len(df)
    uid = df.iloc[idx]["uid"]
    j = (idx + n // 2) % n
    while df.iloc[j]["uid"] == uid:
        j = (j + 1) % n
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    print(f"Dane CSV: {REPORTS_CSV} | Split: {args.split} | CLAHE: {not args.no_clahe} | Probe: {USE_PROBE}")

    model = MedicalVLM(hf_token=HF_TOKEN, use_probe=USE_PROBE, probe_dropout=0.0)
    device = model.llm.device

    model.connector.load_state_dict(torch.load(MLP_FILE, map_location=device, weights_only=True))
    if USE_PROBE:
        model.probe.load_state_dict(torch.load(PROBE_FILE, map_location=device, weights_only=True))
        model.hint.load_state_dict(torch.load(HINT_FILE, map_location=device, weights_only=True))
    if USE_LORA:
        model.llm.load_adapter(LORA_FILE)
    model.eval()

    prompt_len = len(model.tokenizer(PROMPT, add_special_tokens=False)["input_ids"])

    dataset = DatasetLoad(
        REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
        split=args.split, is_training=False, balance=False,
        use_clahe=not args.no_clahe, return_meta=False,
    )
    num_samples = len(dataset) if MAX_SAMPLES is None else min(MAX_SAMPLES, len(dataset))

    losses = {v: [] for v in VARIANTS}

    for idx in tqdm(range(num_samples), desc="Test użycia obrazu"):
        img_real, report = dataset[idx]
        img_other, _ = dataset[other_patient_idx(dataset.file, idx)]

        full_text = PROMPT + str(report).strip() + "<|eot_id|>"
        tok = model.tokenizer(
            full_text,
            truncation=True,
            max_length=MAX_LEN,
            add_special_tokens=False,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device)
        attention_mask = tok["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[:, :prompt_len] = -100

        img_real = img_real.unsqueeze(0).to(device)
        inputs = {
            "Oryginał": img_real,
            "Inny pacjent": img_other.unsqueeze(0).to(device),
            "Pusty (zera)": torch.zeros_like(img_real),
            "Szum Gaussa": torch.randn_like(img_real),
        }

        for name, img_var in inputs.items():
            val = sample_loss(model, img_var, input_ids, attention_mask, labels, device)
            if not math.isnan(val):
                losses[name].append(val)

    real_mean = float(np.mean(losses["Oryginał"]))

    print("-" * 64)
    print(f"{'WARIANT OBRAZU':<18} | {'LOSS':>8} | {'Δ LOSS (%)':>18} | {'PPL':>8}")
    print("-" * 64)
    for name in VARIANTS:
        mean_l = float(np.mean(losses[name]))
        ppl = math.exp(mean_l)
        if name == "Oryginał":
            print(f"{name:<18} | {mean_l:>8.4f} | {'---':>18} | {ppl:>8.2f}")
        else:
            delta = mean_l - real_mean
            pct = (delta / real_mean) * 100.0
            delta_str = f"{delta:>+8.4f} ({pct:>+5.1f}%)"
            print(f"{name:<18} | {mean_l:>8.4f} | {delta_str:>18} | {ppl:>8.2f}")
    print("-" * 64)
    print(f"N = {len(losses['Oryginał'])} zdjęć | MLP: {os.path.basename(MLP_FILE)}")
    print("-" * 64)


if __name__ == "__main__":
    main()
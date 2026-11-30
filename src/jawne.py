import os
import sys
import json
import argparse
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import (
    REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
    CKPT_DIR, PROBE_LABELS, PROMPT,
)
try:
    from TOKEN import HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN
except ImportError:
    HF_TOKEN = None

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from bert_score import score
import sklearn.utils.sparsefuncs
import radeval.metrics._chexbert_base

_orig_count_nonzero = sklearn.utils.sparsefuncs.count_nonzero


def chexbert_patch(X, axis=None):
    if type(X).__name__ == 'matrix':
        X = np.asarray(X)
    if not hasattr(X, 'format'):
        return np.count_nonzero(X, axis=axis)
    return _orig_count_nonzero(X, axis=axis)


radeval.metrics._chexbert_base.count_nonzero = chexbert_patch
from radeval import RadEval

from src.dataset import DatasetLoad
from src.bridge import MedicalVLM

USE_PROBE = False
USE_LORA = True

MLP_FILE = os.path.join(CKPT_DIR, "wagi_mlp.pt")
LORA_FILE = os.path.join(CKPT_DIR, "lora_adaptery")
HINT_FILE = os.path.join(CKPT_DIR, "wagi_hint_probe.pt")
PROBE_FILE = os.path.join(CKPT_DIR, "wagi_probe.pt")
PROBS_FILE = os.path.join(CKPT_DIR, "probe_probs.pt")

OUTPUT_DIR = Path("E:/Praca_inzynierska/wyniki_test")

PROB_THRESHOLD = 0.50
MAX_FINDINGS = 5
MAX_SAMPLES = None

NUM_BEAMS = 1
REPETITION_PENALTY = 1.0
NO_REPEAT_NGRAM = 3
MAX_NEW_TOKENS = 256

DISPLAY_NAME = {
    "effusion": "pleural effusion",
}


def format_probe_hint(probs_tensor: torch.Tensor) -> str:
    probs = probs_tensor.tolist()
    detected = [
        (DISPLAY_NAME.get(label, label), p)
        for label, p in zip(PROBE_LABELS, probs)
        if p >= PROB_THRESHOLD
    ]
    detected.sort(key=lambda x: x[1], reverse=True)
    detected = detected[:MAX_FINDINGS]

    if detected:
        items = ", ".join(f"{name} ({p:.2f})" for name, p in detected)
        return f"Auxiliary classifier predictions: {items}."
    return "Auxiliary classifier predictions: no obvious abnormalities detected."


def inject_hint_into_prompt(base_prompt: str, hint_text: str) -> str:
    marker = "<|eot_id|>"
    if marker in base_prompt:
        head, tail = base_prompt.split(marker, 1)
        return f"{head.rstrip()}\n{hint_text}{marker}{tail}"
    return f"{base_prompt.rstrip()}\n{hint_text}"


def compute_metrics(refs: list, hyps: list) -> dict:
    all_results = {}
    metric_groups = [
        ("NLG (BLEU, ROUGE)", ["bleu", "rouge"]),
        ("Kliniczne (CheXbert)", ["f1chexbert"]),
    ]

    for name, metrics in metric_groups:
        print(f"Obliczanie: {name} ...")
        try:
            try:
                evaluator = RadEval(metrics=metrics, detailed=True)
            except TypeError:
                evaluator = RadEval(metrics=metrics)
            all_results.update(evaluator(refs=refs, hyps=hyps))
        except Exception as e:
            print(f"Błąd podczas liczenia {name}: {type(e).__name__}: {e}")

    print("Obliczanie: Semantyczne (BERTScore) ...")
    try:
        P, R, F1 = score(hyps, refs, lang="en", verbose=False)
        all_results["bertscore_precision"] = P.mean().item()
        all_results["bertscore_recall"] = R.mean().item()
        all_results["bertscore_f1"] = F1.mean().item()
    except Exception as e:
        print(f"Błąd podczas liczenia BERTScore: {type(e).__name__}: {e}")

    return all_results


def flatten_numeric(metrics: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in metrics.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            flat.update(flatten_numeric(v, key))
        elif isinstance(v, (int, float, np.floating)):
            flat[key] = float(v)
    return flat


@torch.no_grad()
def generate_one(model, img_tensor, prompt_text, device, gen_kwargs) -> str:
    tok = model.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
    output = model.generate(
        images=img_tensor,
        text_input_ids=tok["input_ids"].to(device),
        attention_mask=tok["attention_mask"].to(device),
        **gen_kwargs,
    )
    return model.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="test", choices=["val", "test"])
    ap.add_argument("--no_clahe", action="store_true")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    probs_cache = torch.load(PROBS_FILE, weights_only=True)

    print(
        f"Dane CSV: {REPORTS_CSV} | Split: {args.split} | "
        f"CLAHE: {not args.no_clahe} | Próg: {PROB_THRESHOLD}"
    )

    model = MedicalVLM(hf_token=HF_TOKEN, use_probe=USE_PROBE, probe_dropout=0.0)
    device = model.llm.device

    model.connector.load_state_dict(torch.load(MLP_FILE, map_location=device, weights_only=True))
    if USE_PROBE:
        model.probe.load_state_dict(torch.load(PROBE_FILE, map_location=device, weights_only=True))
        model.hint.load_state_dict(torch.load(HINT_FILE, map_location=device, weights_only=True))
    if USE_LORA:
        model.llm.load_adapter(LORA_FILE)
    model.eval()

    terminators = [
        model.tokenizer.eos_token_id,
        model.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]
    gen_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "eos_token_id": terminators,
        "do_sample": False,
        "num_beams": NUM_BEAMS,
        "repetition_penalty": REPETITION_PENALTY,
    }
    if NO_REPEAT_NGRAM > 0:
        gen_kwargs["no_repeat_ngram_size"] = NO_REPEAT_NGRAM

    dataset = DatasetLoad(
        REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
        split=args.split, is_training=False, balance=False,
        use_clahe=not args.no_clahe, return_meta=False,
    )
    num_samples = len(dataset) if MAX_SAMPLES is None else min(MAX_SAMPLES, len(dataset))

    rows = []
    for idx in tqdm(range(num_samples), desc="Generowanie (bazowy vs jawne predykcje)"):
        img_tensor, true_report = dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        row = dataset.file.iloc[idx]
        fn = row["filename"]

        if fn not in probs_cache:
            raise KeyError(f"Brak predykcji dla '{fn}' w pliku {PROBS_FILE}.")

        hint_text = format_probe_hint(probs_cache[fn])
        hint_prompt = inject_hint_into_prompt(PROMPT, hint_text)

        rep_base = generate_one(model, img_tensor, PROMPT, device, gen_kwargs)
        rep_hint = generate_one(model, img_tensor, hint_prompt, device, gen_kwargs)

        rows.append({
            "Indeks": idx,
            "Plik obrazu": fn,
            "MeSH": row.get("MeSH", "Brak danych"),
            "Podpowiedź (Probe)": hint_text,
            "Prawdziwy Raport": true_report,
            "Raport Bazowy": rep_base,
            "Raport z Predykcjami": rep_hint,
        })

    tag = f"explicit_prompt_{args.split}_{'noclahe' if args.no_clahe else 'clahe'}_thr{PROB_THRESHOLD}"
    csv_path = OUTPUT_DIR / f"porownanie_{num_samples}_{tag}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nZapisano raporty porównawcze do: {csv_path}")

    refs = [r["Prawdziwy Raport"] for r in rows]
    hyps_base = [r["Raport Bazowy"] for r in rows]
    hyps_hint = [r["Raport z Predykcjami"] for r in rows]

    print("\n--- Metryki: Prompt bazowy ---")
    metrics_base = compute_metrics(refs, hyps_base)
    print("\n--- Metryki: Prompt z jawnymi predykcjami ---")
    metrics_hint = compute_metrics(refs, hyps_hint)

    json_path = OUTPUT_DIR / f"metryki_{tag}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"bazowy": metrics_base, "jawne_predykcje": metrics_hint}, f, indent=4, default=str)

    flat_base = flatten_numeric(metrics_base)
    flat_hint = flatten_numeric(metrics_hint)
    common_keys = [k for k in flat_base if k in flat_hint]

    print("\n" + "-" * 78)
    print(f"{'METRYKA':<36} | {'BAZOWY':>9} | {'JAWNE PRED.':>11} | {'Δ':>10}")
    print("-" * 78)
    for k in common_keys:
        b, h = flat_base[k], flat_hint[k]
        print(f"{k:<36} | {b:>9.4f} | {h:>11.4f} | {(h - b):>+10.4f}")
    print("-" * 78)
    print(f"N = {num_samples} zdjęć | MLP: {os.path.basename(MLP_FILE)} | Probs: {os.path.basename(PROBS_FILE)}")
    print("-" * 78)


if __name__ == "__main__":
    main()
import os
import sys
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import (
    REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR, CKPT_DIR,
    MLP_PATH, LORA_PATH, HINT_PATH, PROBE_PATH, PROBS_PATH, PROMPT,
)
from TOKEN import HF_TOKEN
os.environ["HF_TOKEN"] = HF_TOKEN

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import get_cosine_schedule_with_warmup
import matplotlib.pyplot as plt

from src.dataset import DatasetLoad
from src.bridge import MedicalVLM

MAX_LEN = 384

WEIGHT_DECAY_ADAM = 0.01
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

MLP_ONLY_LR = 5e-4
HINT_ONLY_LR = 1e-3
MLP_LORA_LR = 2e-5
HINT_LORA_LR = 5e-5
LORA_LR = 2e-5
WARMUP = 0.05


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=['mlp', 'lora'], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--use_probe", action="store_true")
    parser.add_argument("--no_clahe", action="store_true")
    parser.add_argument("--probe_dropout", type=float, default=0.2)
    args = parser.parse_args()

    clahe_suffix = "_noclahe" if args.no_clahe else ""
    run_suffix = ("_probe" if args.use_probe else "") + clahe_suffix

    mlp_stage1_path = MLP_PATH.replace(".pt", f"_stage1{run_suffix}.pt")
    hint_stage1_path = HINT_PATH.replace(".pt", f"_stage1{run_suffix}.pt")
    mlp_final_path = MLP_PATH.replace(".pt", f"{run_suffix}.pt")
    hint_final_path = HINT_PATH.replace(".pt", f"{run_suffix}.pt")
    lora_path = LORA_PATH + run_suffix

    probe_path = PROBE_PATH.replace(".pt", f"{clahe_suffix}.pt")
    probs_path = PROBS_PATH.replace(".pt", f"{clahe_suffix}.pt")

    os.makedirs(CKPT_DIR, exist_ok=True)
    print(
        f"\n{'=' * 50}\n"
        f"START TRENINGU | ETAP: {args.stage.upper()} | PROBE: {args.use_probe} | CLAHE: {not args.no_clahe}\n"
        f"{'=' * 50}\n"
    )

    if args.use_probe:
        for path in (probe_path, probs_path):
            if not os.path.exists(path):
                print(f"Brak pliku {path}. Najpierw uruchom train_probe.py{' --no_clahe' if args.no_clahe else ''}.")
                sys.exit(1)

    train_dataset = DatasetLoad(
        REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
        split='train', is_training=True,
        use_clahe=not args.no_clahe, balance=True, return_meta=args.use_probe,
    )
    val_dataset = DatasetLoad(
        REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR,
        split='val', is_training=False,
        use_clahe=not args.no_clahe, balance=False, return_meta=args.use_probe,
    )

    model = MedicalVLM(hf_token=HF_TOKEN, use_probe=args.use_probe, probe_dropout=args.probe_dropout)
    dev = model.llm.device

    probs_cache = None
    if args.use_probe:
        model.probe.load_state_dict(torch.load(probe_path, map_location=dev, weights_only=True))
        probs_cache = torch.load(probs_path, weights_only=True)
        print("Załadowano wagi probe'a i jego predykcje (OOF).")

    prompt_len = len(model.tokenizer(PROMPT, add_special_tokens=False)["input_ids"])

    if args.stage == 'lora':
        if os.path.exists(mlp_stage1_path):
            model.connector.load_state_dict(torch.load(mlp_stage1_path, map_location=dev, weights_only=True))
            print(f"Załadowano wagi MLP: {mlp_stage1_path}")
        else:
            print(f"Brak pliku {mlp_stage1_path}.")
            sys.exit(1)

        if args.use_probe:
            if os.path.exists(hint_stage1_path):
                model.hint.load_state_dict(torch.load(hint_stage1_path, map_location=dev, weights_only=True))
                print(f"Załadowano wagi HintProjector: {hint_stage1_path}")
            else:
                print(f"Brak pliku {hint_stage1_path}.")
                sys.exit(1)

    groups = []

    # zawsze odblokowane mlp, uczenie nawet przy lora dla poprawy wag
    for p in model.connector.parameters():
        p.requires_grad = True

    # mniejszy lr mlp dla lory
    lr_mlp = MLP_ONLY_LR if args.stage == 'mlp' else MLP_LORA_LR
    groups.append({"params": list(model.connector.parameters()), "lr": lr_mlp})

    if args.use_probe:
        lr_hint = HINT_ONLY_LR if args.stage == 'mlp' else HINT_LORA_LR
        groups.append({"params": list(model.hint.parameters()), "lr": lr_hint, "weight_decay": 0.0})

    if args.stage == 'lora':
        try:
            model.llm = prepare_model_for_kbit_training(model.llm)
        except Exception:
            pass

        lora_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=LORA_DROPOUT, bias="none", task_type=TaskType.CAUSAL_LM,
        )
        model.llm = get_peft_model(model.llm, lora_config)
        model.llm.print_trainable_parameters()

        groups.append({"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": LORA_LR})

    all_params = [p for g in groups for p in g["params"]]

    def collate_fn(batch):
        images = torch.stack([b[0] for b in batch])
        full_texts = [PROMPT + str(b[1]).strip() + "<|eot_id|>" for b in batch]
        tok = model.tokenizer(
            full_texts, padding=True, truncation=True, max_length=MAX_LEN,
            add_special_tokens=False, return_tensors="pt",
        )
        labels = tok["input_ids"].clone()
        labels[:, :prompt_len] = -100
        labels[tok["attention_mask"] == 0] = -100
        probs = torch.stack([probs_cache[b[3]] for b in batch]) if args.use_probe else None
        return images, tok["input_ids"], tok["attention_mask"], labels, probs

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    def compute_loss(images, input_ids, attention_mask, labels, probs=None):
        out = model(images, input_ids, attention_mask, probs=probs)
        p = model.prefix_len
        ignore = torch.full((images.shape[0], model.num_visual), -100, dtype=labels.dtype, device=labels.device)
        full_labels = torch.cat([labels[:, :p], ignore, labels[:, p:]], dim=1)

        logits = out.logits[:, :-1].float()
        targets = full_labels[:, 1:]

        if not (targets != -100).any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY_ADAM)
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP * total_steps), num_training_steps=total_steps
    )

    best_val = float("inf")
    train_losses = []
    val_losses = []
    print("\nRozpoczęcie trenowania.")

    try:
        for epoch in range(args.epochs):
            print(f"\n--- EPOKA {epoch + 1}/{args.epochs} ---")
            model.train()
            total_train = 0.0
            optimizer.zero_grad()
            bar = tqdm(train_loader, desc="Trenowanie")

            for step, (images, input_ids, attention_mask, labels, probs) in enumerate(bar):
                images, input_ids = images.to(dev), input_ids.to(dev)
                attention_mask, labels = attention_mask.to(dev), labels.to(dev)
                probs = probs.to(dev) if probs is not None else None

                loss = compute_loss(images, input_ids, attention_mask, labels, probs)
                (loss / args.grad_accum).backward()

                if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                total_train += loss.item()
                bar.set_postfix({"Loss": f"{loss.item():.4f}"})

            avg_train = total_train / len(train_loader)

            model.eval()
            total_val = 0.0
            with torch.no_grad():
                for images, input_ids, attention_mask, labels, probs in tqdm(val_loader, desc="Walidacja"):
                    images, input_ids = images.to(dev), input_ids.to(dev)
                    attention_mask, labels = attention_mask.to(dev), labels.to(dev)
                    probs = probs.to(dev) if probs is not None else None
                    total_val += compute_loss(images, input_ids, attention_mask, labels, probs).item()

            avg_val = total_val / len(val_loader)
            train_losses.append(avg_train)
            val_losses.append(avg_val)

            print(f"Podsumowanie Epoki {epoch + 1}: Train Loss = {avg_train:.4f} | Val Loss = {avg_val:.4f}")
            if avg_val < best_val:
                best_val = avg_val
                print("Nowy najlepszy val loss...")
                if args.stage == 'mlp':
                    torch.save(model.connector.state_dict(), mlp_stage1_path)
                    if args.use_probe:
                        torch.save(model.hint.state_dict(), hint_stage1_path)
                elif args.stage == 'lora':
                    model.llm.save_pretrained(lora_path)
                    torch.save(model.connector.state_dict(), mlp_final_path)
                    if args.use_probe:
                        torch.save(model.hint.state_dict(), hint_final_path)

    except KeyboardInterrupt:
        print("\nPrzerwano ręcznie.")
    finally:
        if len(train_losses) > 0:
            plt.figure(figsize=(10, 6))
            epochs_range = range(1, len(train_losses) + 1)
            plt.plot(epochs_range, train_losses, label='Train Loss', marker='o', color='blue')
            plt.plot(epochs_range, val_losses, label='Validation Loss', marker='s', color='red')
            plt.title(f'Wykres procesu uczenia - Etap: {args.stage.upper()}{run_suffix}')
            plt.xlabel('Epoka')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)

            plot_path = os.path.join(CKPT_DIR, f"loss_curve_{args.stage}{run_suffix}.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"\nZapisano wykres uczenia do: {plot_path}")
            plt.close()


if __name__ == "__main__":
    train()
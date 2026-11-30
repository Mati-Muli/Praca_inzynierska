import os
os.environ["HF_HOME"] = "E:/huggingface_cache"
import sys
import argparse
import torch
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from TOKEN import HF_TOKEN
from src.dataset import DatasetLoad, PROBE_LABELS
from src.bridge import MedicalVLM
from src.visual import gen_heatmap

REPORTS_CSV = "E:/Praca_inzynierska/data/indiana_reports.csv"
PROJECTIONS_CSV = "E:/Praca_inzynierska/data/indiana_projections.csv"
IMAGES_DIR = "E:/Praca_inzynierska/data/images/images_normalized"

CKPT_DIR = "E:/Praca_inzynierska/checkpoints"
MLP_PATH = os.path.join(CKPT_DIR, "wagi_mlp.pt")
LORA_PATH = os.path.join(CKPT_DIR, "lora_adaptery")
HINT_PATH = os.path.join(CKPT_DIR, "wagi_hint.pt")
PROBE_PATH = os.path.join(CKPT_DIR, "wagi_probe.pt")

PROMPT = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
          "You are an expert radiologist. Describe the findings in this chest X-ray."
          "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, default=99)
    parser.add_argument("--use_probe", action="store_true")
    parser.add_argument("--no_clahe", action="store_true")
    args = parser.parse_args()

    clahe_suffix = "_noclahe" if args.no_clahe else ""
    run_suffix = ("_probe" if args.use_probe else "") + clahe_suffix
    mlp_path = MLP_PATH.replace(".pt", f"{run_suffix}.pt")
    lora_path = LORA_PATH + run_suffix
    hint_path = HINT_PATH.replace(".pt", f"{run_suffix}.pt")
    probe_path = PROBE_PATH.replace(".pt", f"{clahe_suffix}.pt")

    print(f"Ładowanie modelu... | PROBE: {args.use_probe} | CLAHE: {not args.no_clahe}")
    model = MedicalVLM(hf_token=HF_TOKEN, atten="eager", use_probe=args.use_probe)
    dev = model.llm.device

    model.connector.load_state_dict(torch.load(mlp_path, map_location=dev, weights_only=True))
    model.llm.load_adapter(lora_path)
    if args.use_probe:
        model.probe.load_state_dict(torch.load(probe_path, map_location=dev, weights_only=True))
        model.hint.load_state_dict(torch.load(hint_path, map_location=dev, weights_only=True))
    model.eval()

    dataset = DatasetLoad(REPORTS_CSV, PROJECTIONS_CSV, IMAGES_DIR, split='test', is_training=False,
                          use_clahe=not args.no_clahe)
    img_tensor, true_report = dataset[args.idx]
    img_tensor = img_tensor.unsqueeze(0).to(dev)

    text_inputs = model.tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt")
    input_ids = text_inputs["input_ids"].to(dev)
    attention_mask = text_inputs["attention_mask"].to(dev)

    terminators = [
        model.tokenizer.eos_token_id,
        model.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]

    print("\nGenerowanie raportu oraz ekstrakcja wag...")
    output = model.generate(
        images=img_tensor,
        text_input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=256,
        eos_token_id=terminators,
        do_sample=False,
        repetition_penalty=1.1,
        output_attentions=True,  # wektory uwagi do heatmapy
        return_dict_in_generate=True
    )

    output_ids = output.sequences[0]
    generated = model.tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    row = dataset.file.iloc[args.idx]

    print("\n" + "=" * 50 + "\nPRAWDZIWY RAPORT:\n" + true_report)
    print("\nMeSH:", row['MeSH'])
    print("\n" + "=" * 50 + "\nWYGENEROWANY RAPORT:\n" + generated)

    if args.use_probe:
        ranked = sorted(zip(PROBE_LABELS, model.last_probs[0].cpu().tolist()), key=lambda x: -x[1])
        shown = [f"{l}: {p:.2f}" for l, p in ranked if p >= 0.3] or [f"{l}: {p:.2f}" for l, p in ranked[:3]]
        print("\n" + "=" * 50 + "\nPREDYKCJE LINEAR PROBE:\n" + ", ".join(shown))
    print("=" * 50 + "\n")

    img_path = os.path.join(IMAGES_DIR, row['filename'])

    fig = gen_heatmap(output.attentions, img_path)
    plt.show()


if __name__ == "__main__":
    main()
import os
import sys
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import CKPT_DIR, PROMPT, PROBE_LABELS
try:
    from TOKEN import HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN
except ImportError:
    HF_TOKEN = None

import cv2
import torch
import matplotlib.pyplot as plt

from src.dataset import get_transforms
from src.bridge import (
    MedicalVLM,
    LinearProbe,
    HintProjector,
    NUM_PATCHES,
    NUM_CLASSES,
)
from src.visual import gen_heatmap

MLP_FILE = os.path.join(CKPT_DIR, "wagi_mlp.pt")
MLP_PROBE_FILE = os.path.join(CKPT_DIR, "wagi_mlp_probe.pt")
LORA_FILE = os.path.join(CKPT_DIR, "lora_adaptery")
LORA_PROBE_FILE = os.path.join(CKPT_DIR, "lora_adaptery_probe")
HINT_FILE = os.path.join(CKPT_DIR, "wagi_hint_probe.pt")
PROBE_FILE = os.path.join(CKPT_DIR, "wagi_probe.pt")

DEFAULT_CFG = {
    "use_clahe": False,
    "use_probe": False,
    "use_lora": True,
    "loaded_adapters": set(),
    "max_new_tokens": 256,
    "no_repeat_ngram": 3,
    "num_beams": 1,
    "output_dir": Path("E:/Praca_inzynierska/wyniki_app"),
}


def get_mlp_file(use_probe: bool) -> str:
    return MLP_PROBE_FILE if use_probe else MLP_FILE


def get_lora_file(use_probe: bool) -> str:
    return LORA_PROBE_FILE if use_probe else LORA_FILE


def select_image_dialog() -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Wybierz zdjęcie RTG klatki piersiowej",
        filetypes=[
            ("Obrazy RTG", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
            ("Wszystkie pliki", "*.*"),
        ],
    )
    root.destroy()
    return path


def select_dir_dialog(initial_dir: Path) -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askdirectory(
        title="Wybierz folder zapisu wyników",
        initialdir=str(initial_dir) if initial_dir.exists() else None,
    )
    root.destroy()
    return path


def load_image_tensor(img_path: str, transform) -> torch.Tensor:
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(
            "Nie udało się wczytać obrazu (sprawdź format pliku oraz brak polskich znaków w ścieżce)."
        )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return transform(image=image)["image"].unsqueeze(0)


def apply_lora_setting(model, cfg: dict, enable: bool) -> bool:
    if enable:
        adapter_name = "probe" if cfg["use_probe"] else "base"
        lora_path = get_lora_file(cfg["use_probe"])

        if adapter_name not in cfg["loaded_adapters"]:
            if not os.path.exists(lora_path):
                print(f"Brak folderu z adapterami LoRA: {lora_path}")
                return False
            model.llm.load_adapter(lora_path, adapter_name=adapter_name)
            cfg["loaded_adapters"].add(adapter_name)

        model.llm.set_adapter(adapter_name)
        model.llm.enable_adapters()
        return True
    else:
        if cfg["loaded_adapters"]:
            model.llm.disable_adapters()
        return False


def apply_probe_setting(model, device, cfg: dict, enable: bool) -> bool:
    mlp_path = get_mlp_file(enable)
    required_files = [mlp_path]
    if enable:
        required_files.extend([PROBE_FILE, HINT_FILE])
    if cfg["use_lora"]:
        required_files.append(get_lora_file(enable))

    missing = [p for p in required_files if not os.path.exists(p)]
    if missing:
        print("Brak wymaganych plików dla wybranego trybu:\n  " + "\n  ".join(missing))
        return cfg["use_probe"]

    if enable:
        if not hasattr(model, "probe") or not hasattr(model, "hint"):
            in_dim = model.connector.proj[0].in_features
            out_dim = model.connector.proj[-1].out_features

            model.probe = LinearProbe(2 * in_dim, NUM_CLASSES).to(device)
            model.probe.load_state_dict(torch.load(PROBE_FILE, map_location=device, weights_only=True))
            for param in model.probe.parameters():
                param.requires_grad = False
            model.probe.eval()

            model.hint = HintProjector(NUM_CLASSES, out_dim, p_drop=0.0).to(device)
            model.hint.load_state_dict(torch.load(HINT_FILE, map_location=device, weights_only=True))
            model.hint.eval()

        model.use_probe = True
        model.num_visual = NUM_PATCHES + 1
    else:
        model.use_probe = False
        model.num_visual = NUM_PATCHES
        model.last_probs = None

    model.connector.load_state_dict(torch.load(mlp_path, map_location=device, weights_only=True))
    cfg["use_probe"] = enable

    if cfg["use_lora"]:
        apply_lora_setting(model, cfg, True)

    return enable


def load_model(cfg: dict):
    t0 = time.perf_counter()
    model = MedicalVLM(
        hf_token=HF_TOKEN,
        atten="eager",
        use_probe=cfg["use_probe"],
        probe_dropout=0.0,
    )
    device = model.llm.device

    mlp_path = get_mlp_file(cfg["use_probe"])
    model.connector.load_state_dict(torch.load(mlp_path, map_location=device, weights_only=True))

    if cfg["use_probe"]:
        model.probe.load_state_dict(torch.load(PROBE_FILE, map_location=device, weights_only=True))
        model.hint.load_state_dict(torch.load(HINT_FILE, map_location=device, weights_only=True))

    if cfg["use_lora"]:
        cfg["use_lora"] = apply_lora_setting(model, cfg, True)

    model.eval()

    elapsed = time.perf_counter() - t0
    print(f"Model gotowy ({elapsed:.1f} s) | Urządzenie: {device}")
    return model, device


@torch.no_grad()
def run_inference(model, img_tensor, device, cfg: dict):
    tok = model.tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt")
    terminators = [
        model.tokenizer.eos_token_id,
        model.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]

    gen_kwargs = {
        "max_new_tokens": cfg["max_new_tokens"],
        "eos_token_id": terminators,
        "do_sample": False,
        "num_beams": cfg["num_beams"],
        "output_attentions": True,
        "return_dict_in_generate": True,
    }
    if cfg["no_repeat_ngram"] > 0:
        gen_kwargs["no_repeat_ngram_size"] = cfg["no_repeat_ngram"]

    t0 = time.perf_counter()
    outputs = model.generate(
        images=img_tensor.to(device),
        text_input_ids=tok["input_ids"].to(device),
        attention_mask=tok["attention_mask"].to(device),
        **gen_kwargs,
    )
    elapsed = time.perf_counter() - t0

    seq = outputs.sequences[0]
    report = model.tokenizer.decode(seq, skip_special_tokens=True).strip()
    num_tokens = int(seq.shape[0])

    probe_preds = None
    if model.use_probe and model.last_probs is not None:
        probs = model.last_probs.squeeze(0).cpu().tolist()
        probe_preds = sorted(zip(PROBE_LABELS, probs), key=lambda x: x[1], reverse=True)

    return report, outputs.attentions, elapsed, num_tokens, probe_preds


def clear_results(state: dict):
    state["report"] = None
    state["attentions"] = None
    state["probe_preds"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def status_flag(val: bool) -> str:
    return "WŁĄCZONY" if val else "WYŁĄCZONY"


def settings_menu(model, device, cfg: dict, state: dict):
    transform_changed = False

    while True:
        print("\n" + "=" * 62)
        print("  USTAWIENIA SYSTEMU")
        print("=" * 62)
        print(f"  [1] Filtr CLAHE                  : {status_flag(cfg['use_clahe'])}")
        print(f"  [2] Klasyfikator Linear Probe    : {status_flag(cfg['use_probe'])}")
        print(f"  [3] Adaptery LoRA                : {status_flag(cfg['use_lora'])}")
        print(f"  [4] Maks. liczba tokenów         : {cfg['max_new_tokens']}")
        print(f"  [5] Blokada n-gramów (0 = brak)  : {cfg['no_repeat_ngram']}")
        print(f"  [6] Liczba wiązek (num_beams)    : {cfg['num_beams']}")
        print(f"  [7] Folder zapisu wyników        : {cfg['output_dir']}")
        print("  [0] Powrót do menu głównego")
        print("=" * 62)

        sub = input("Wybierz opcję [0-7]: ").strip()

        match sub:
            case "1":
                cfg["use_clahe"] = not cfg["use_clahe"]
                transform_changed = True
                clear_results(state)
                print(f"CLAHE ustawiono na: {status_flag(cfg['use_clahe'])}")

            case "2":
                target = not cfg["use_probe"]
                ok = apply_probe_setting(model, device, cfg, target)
                if ok == target:
                    clear_results(state)
                    print(f"Linear Probe ustawiono na: {status_flag(cfg['use_probe'])}")
                    print(f"Aktywne wagi MLP : {os.path.basename(get_mlp_file(cfg['use_probe']))}")
                    if cfg["use_lora"]:
                        print(f"Aktywne LoRA     : {os.path.basename(get_lora_file(cfg['use_probe']))}")

            case "3":
                target = not cfg["use_lora"]
                ok = apply_lora_setting(model, cfg, target)
                if ok == target:
                    cfg["use_lora"] = target
                    clear_results(state)
                    print(f"Adaptery LoRA ustawiono na: {status_flag(cfg['use_lora'])}")

            case "4":
                val = input(f"Nowa maks. liczba tokenów [aktualnie {cfg['max_new_tokens']}]: ").strip()
                try:
                    n = int(val)
                    if 16 <= n <= 1024:
                        cfg["max_new_tokens"] = n
                        print(f"Ustawiono max_new_tokens = {n}")
                    else:
                        print("Podaj wartość z zakresu 16–1024.")
                except ValueError:
                    print("Nieprawidłowa liczba całkowita.")

            case "5":
                val = input(f"Rozmiar blokowanego n-gramu (0 = wyłączone) [aktualnie {cfg['no_repeat_ngram']}]: ").strip()
                try:
                    n = int(val)
                    if 0 <= n <= 10:
                        cfg["no_repeat_ngram"] = n
                        print(f"Ustawiono no_repeat_ngram_size = {n}")
                    else:
                        print("Podaj wartość z zakresu 0–10.")
                except ValueError:
                    print("Nieprawidłowa liczba całkowita.")

            case "6":
                val = input(f"Liczba wiązek num_beams (1 = greedy) [aktualnie {cfg['num_beams']}]: ").strip()
                try:
                    n = int(val)
                    if 1 <= n <= 8:
                        cfg["num_beams"] = n
                        print(f"Ustawiono num_beams = {n}")
                    else:
                        print("Podaj wartość z zakresu 1–8.")
                except ValueError:
                    print("Nieprawidłowa liczba całkowita.")

            case "7":
                chosen = select_dir_dialog(cfg["output_dir"])
                if chosen:
                    cfg["output_dir"] = Path(chosen)
                    cfg["output_dir"].mkdir(parents=True, exist_ok=True)
                    print(f"Zmieniono folder zapisu na: {cfg['output_dir']}")
                else:
                    print("Anulowano zmianę folderu.")

            case "0":
                break

            case _:
                print("Nieprawidłowa opcja. Wybierz cyfrę od 0 do 7.")

    return transform_changed


def print_menu(state: dict, cfg: dict):
    img_name = Path(state["path"]).name if state["path"] else "brak"
    rep_status = "wygenerowany" if state["report"] else "brak"
    flags = (
        f"CLAHE: {'ON' if cfg['use_clahe'] else 'OFF'} | "
        f"Probe: {'ON' if cfg['use_probe'] else 'OFF'} | "
        f"LoRA: {'ON' if cfg['use_lora'] else 'OFF'}"
    )

    print("\n" + "=" * 62)
    print("  SYSTEM OPISYWANIA ZDJĘĆ RTG")
    print("=" * 62)
    print(f"  Zdjęcie : {img_name} | Raport: {rep_status}")
    print(f"  Tryb    : {flags}")
    print("-" * 62)
    print("  [1] Wybierz zdjęcie RTG")
    print("  [2] Wygeneruj raport")
    print("  [3] Wyświetl mapę ciepła")
    print("  [4] Zapisz wyniki")
    print("  [5] Ustawienia")
    print("  [6] Informacje o systemie")
    print("  [0] Wyjście")
    print("=" * 62)


def main():
    cfg = {**DEFAULT_CFG, "loaded_adapters": set()}
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)

    transform = get_transforms(is_training=False, use_clahe=cfg["use_clahe"])
    model, device = load_model(cfg)

    state = {
        "path": None,
        "tensor": None,
        "report": None,
        "attentions": None,
        "probe_preds": None,
    }

    while True:
        print_menu(state, cfg)
        choice = input("Wybierz opcję [0-6]: ").strip()

        match choice:
            case "1":
                path = select_image_dialog()
                if not path:
                    print("Anulowano wybór pliku.")
                    continue
                try:
                    tensor = load_image_tensor(path, transform)
                except Exception as e:
                    print(f"Błąd wczytywania zdjęcia: {e}")
                    continue

                clear_results(state)
                state["path"] = path
                state["tensor"] = tensor
                print(f"Załadowano zdjęcie: {path}")

            case "2":
                if state["tensor"] is None:
                    print("Najpierw wybierz zdjęcie RTG (opcja 1).")
                    continue

                print("Generowanie raportu...")
                report, attentions, elapsed, n_tok, preds = run_inference(
                    model, state["tensor"], device, cfg
                )
                state["report"] = report
                state["attentions"] = attentions
                state["probe_preds"] = preds

                print("\n" + "-" * 62)
                print("WYGENEROWANY RAPORT RADIOLOGICZNY:")
                print("-" * 62)
                print(report)
                print("-" * 62)
                print(f"Czas generacji: {elapsed:.2f} s ({n_tok / max(elapsed, 1e-6):.1f} tok/s)")

                if preds:
                    top_str = ", ".join(f"{lbl}: {p:.2f}" for lbl, p in preds[:5])
                    print(f"Predykcje Linear Probe (top 5): {top_str}")

            case "3":
                if state["attentions"] is None:
                    print("Najpierw wygeneruj raport (opcja 2), aby zebrać macierze atencji.")
                    continue

                print("Generowanie mapy ciepła (zamknij okno wykresu, aby wrócić do menu)...")
                fig = gen_heatmap(
                    state["attentions"],
                    state["path"],
                    prefix_len=model.prefix_len,
                )
                plt.show()
                plt.close(fig)

            case "4":
                if state["report"] is None:
                    print("Brak wyników do zapisania — najpierw wygeneruj raport (opcja 2).")
                    continue

                stem = Path(state["path"]).stem
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base = f"{stem}_{stamp}"

                txt_path = cfg["output_dir"] / f"{base}_raport.txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"Plik  : {state['path']}\n")
                    f.write(f"Data  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(
                        f"Tryb  : CLAHE={cfg['use_clahe']} | Probe={cfg['use_probe']} | "
                        f"LoRA={cfg['use_lora']} | beams={cfg['num_beams']}\n\n"
                    )
                    f.write("RAPORT:\n")
                    f.write(state["report"] + "\n")
                    if state["probe_preds"]:
                        f.write("\nPREDYKCJE LINEAR PROBE:\n")
                        for lbl, p in state["probe_preds"]:
                            f.write(f"  - {lbl}: {p:.4f}\n")
                print(f"Zapisano raport : {txt_path}")

                png_path = cfg["output_dir"] / f"{base}_heatmap.png"
                fig = gen_heatmap(
                    state["attentions"],
                    state["path"],
                    prefix_len=model.prefix_len,
                )
                fig.savefig(png_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Zapisano mapę   : {png_path}")

            case "5":
                transform_changed = settings_menu(model, device, cfg, state)
                if transform_changed:
                    transform = get_transforms(is_training=False, use_clahe=cfg["use_clahe"])
                    if state["path"] is not None:
                        try:
                            state["tensor"] = load_image_tensor(state["path"], transform)
                            print("Przeliczono tensor aktywnego zdjęcia dla nowego ustawienia CLAHE.")
                        except Exception as e:
                            print(f"Błąd ponownego wczytania zdjęcia: {e}")

            case "6":
                print("\n--- Konfiguracja i zasoby ---")
                print(f"MLP      : {get_mlp_file(cfg['use_probe'])}")
                print(f"LoRA     : {get_lora_file(cfg['use_probe'])} ({status_flag(cfg['use_lora'])})")
                print(f"Probe    : {status_flag(cfg['use_probe'])} | CLAHE: {status_flag(cfg['use_clahe'])}")
                print(
                    f"Generacja: max_tokens={cfg['max_new_tokens']} | "
                    f"no_repeat_ngram={cfg['no_repeat_ngram']} | num_beams={cfg['num_beams']}"
                )
                print(f"Zapis    : {cfg['output_dir']}")
                if torch.cuda.is_available():
                    alloc = torch.cuda.memory_allocated() / 1024**3
                    peak = torch.cuda.max_memory_allocated() / 1024**3
                    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    print(f"GPU      : {torch.cuda.get_device_name(0)}")
                    print(f"VRAM     : {alloc:.2f} GB użyte | {peak:.2f} GB szczyt | {total:.1f} GB łącznie")
                else:
                    print("GPU      : niedostępne (tryb CPU)")

            case "0":
                print("Zamykanie aplikacji...")
                break

            case _:
                print("Nieprawidłowa opcja. Wybierz cyfrę od 0 do 6.")


if __name__ == "__main__":
    main()
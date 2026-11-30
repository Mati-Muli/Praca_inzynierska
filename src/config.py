import os

IS_COLAB = (os.name == "posix") and os.path.exists("/content")

os.environ.setdefault(
    "HF_HOME",
    "/content/huggingface_cache" if IS_COLAB else "E:/huggingface_cache",
)

if IS_COLAB:
    DATA_DIR = "/content/data"
    CKPT_DIR = "/content/drive/MyDrive/Praca_inzynierska/checkpoints"
else:
    DATA_DIR = "E:/Praca_inzynierska/data"
    CKPT_DIR = "E:/Praca_inzynierska/checkpoints"

REPORTS_CSV = os.path.join(DATA_DIR, "indiana_reports.csv")
PROJECTIONS_CSV = os.path.join(DATA_DIR, "indiana_projections.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "images", "images_normalized")

MLP_PATH = os.path.join(CKPT_DIR, "wagi_mlp.pt")
LORA_PATH = os.path.join(CKPT_DIR, "lora_adaptery")
HINT_PATH = os.path.join(CKPT_DIR, "wagi_hint.pt")
PROBE_PATH = os.path.join(CKPT_DIR, "wagi_probe.pt")
PROBS_PATH = os.path.join(CKPT_DIR, "probe_probs.pt")

PROMPT_PREFIX = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
PROMPT_SUFFIX = (
    "You are an expert radiologist. Describe the findings in this chest X-ray."
    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
)
PROMPT = PROMPT_PREFIX + PROMPT_SUFFIX

PROBE_LABELS = [
    "cardiomegaly", "effusion", "pneumothorax", "consolidation", "edema",
    "atelectasis", "pneumonia", "nodule", "fracture", "granuloma",
    "hyperinflation", "opacity",
]

MESH_MAP = {
    "cardiomegaly": ["cardiomegaly", "cardiac shadow/enlarged"],
    "effusion": ["pleural effusion"],
    "pneumothorax": ["pneumothorax"],
    "consolidation": ["consolidation"],
    "edema": ["edema"],
    "atelectasis": ["atelectasis"],
    "pneumonia": ["pneumonia"],
    "nodule": ["nodule"],
    "fracture": ["fracture"],
    "granuloma": ["granuloma"],
    "hyperinflation": ["hyperdistention", "hyperlucent", "emphysema"],
    "opacity": ["opacity", "opacities"],
}

ZS_NAME = {
    "effusion": "pleural effusion",
    "edema": "pulmonary edema",
    "hyperinflation": "hyperinflated lungs",
    "opacity": "lung opacity",
}


def mesh_to_labels(mesh):
    m = str(mesh).lower()
    return [float(any(k in m for k in MESH_MAP[l])) for l in PROBE_LABELS]
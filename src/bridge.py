import src.config  # ustawia HF_HOME przed importem transformers / open_clip
import torch
import torch.nn as nn
import open_clip
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import PROMPT_PREFIX

NUM_PATCHES = 197
NUM_CLASSES = 12


class MLP(nn.Module):
    def __init__(self, in_features=768, out_features=4096):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.GELU(),
            nn.Linear(out_features, out_features)
        )

    def forward(self, x):
        return self.proj(x)


def pool_features(tokens):
    return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)


class LinearProbe(nn.Module):
    def __init__(self, in_features=1536, num_classes=NUM_CLASSES):
        super().__init__()
        self.register_buffer("mu", torch.zeros(in_features))
        self.register_buffer("sd", torch.ones(in_features))
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc((x - self.mu) / self.sd)

class HintProjector(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, out_features=4096, p_drop=0.2):
        super().__init__()
        self.proj = nn.Linear(num_classes, out_features)
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)
        self.null = nn.Parameter(torch.zeros(1, 1, out_features))
        self.p_drop = p_drop
        self.force_null = False

    def forward(self, probs):
        tok = self.proj(probs).unsqueeze(1)
        null = self.null.expand_as(tok).to(tok.dtype)
        if self.force_null:
            return null
        if self.training and self.p_drop > 0:
            drop = torch.rand(tok.size(0), 1, 1, device=tok.device) < self.p_drop
            tok = torch.where(drop, null, tok)
        return tok


class MedicalVLM(nn.Module):
    def __init__(self, hf_token, in_features=768, out_features=4096, atten=None,
                 use_probe=False, probe_dropout=0.2):
        super().__init__()

        # BiomedCLIP
        print("Ładowanie BiomedCLIP'a...")
        clip_model, _, _ = open_clip.create_model_and_transforms(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        self.vision_model = clip_model.visual.trunk
        del clip_model

        for param in self.vision_model.parameters():
            param.requires_grad = False
        self.vision_model.eval()

        # MLP
        print("Ładowanie MLP...")
        self.connector = MLP(in_features=in_features, out_features=out_features)

        # LLM
        llm_path = "meta-llama/Llama-3.1-8B-Instruct"
        print(f"Ładowanie LLM ({llm_path})...")

        self.tokenizer = AutoTokenizer.from_pretrained(llm_path, token=hf_token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        self.prefix_len = len(self.tokenizer(PROMPT_PREFIX, add_special_tokens=False)["input_ids"])

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization_config,
            token=hf_token,
            attn_implementation=atten,
        )

        for param in self.llm.parameters():
            param.requires_grad = False

        self.use_probe = use_probe
        self.num_visual = NUM_PATCHES + (1 if use_probe else 0)
        self.last_probs = None
        if use_probe:
            self.probe = LinearProbe(2 * in_features, NUM_CLASSES)
            for param in self.probe.parameters():
                param.requires_grad = False
            self.hint = HintProjector(NUM_CLASSES, out_features, probe_dropout)
            self.probe.to(self.llm.device)
            self.hint.to(self.llm.device)

        self.vision_model.to(self.llm.device)
        self.connector.to(self.llm.device)

    def train(self, mode=True):
        super().train(mode)
        self.vision_model.eval()
        if self.use_probe:
            self.probe.eval()
        return self

    def _build_inputs(self, images, text_input_ids, attention_mask, probs=None):
        with torch.no_grad():
            patch = self.vision_model.forward_features(images)

        image_embeds = self.connector(patch.float()).to(self.llm.dtype)

        with torch.no_grad():
            text_embeds = self.llm.get_input_embeddings()(text_input_ids)

        p = self.prefix_len
        parts = [text_embeds[:, :p, :], image_embeds]

        if self.use_probe:
            if probs is None:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                    probs = torch.sigmoid(self.probe(pool_features(patch).float()))
            self.last_probs = probs.detach()
            parts.append(self.hint(probs.float()).to(self.llm.dtype))

        parts.append(text_embeds[:, p:, :])
        inputs_embeds = torch.cat(parts, dim=1)

        if self.training and not inputs_embeds.requires_grad:
            inputs_embeds.requires_grad_(True)

        if attention_mask is not None:
            image_mask = torch.ones(
                (attention_mask.shape[0], self.num_visual),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat(
                [attention_mask[:, :p], image_mask, attention_mask[:, p:]], dim=1
            )
        return inputs_embeds, attention_mask

    def forward(self, images, text_input_ids, attention_mask=None, probs=None):
        inputs_embeds, attention_mask = self._build_inputs(images, text_input_ids, attention_mask, probs)
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )

    @torch.no_grad()
    def generate(self, images, text_input_ids, attention_mask=None, probs=None, **kwargs):
        inputs_embeds, attention_mask = self._build_inputs(images, text_input_ids, attention_mask, probs)
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            pad_token_id=self.tokenizer.pad_token_id,
            **kwargs,
        )
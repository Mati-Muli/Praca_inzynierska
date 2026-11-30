import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt


def gen_heatmap(attentions, img_path, prefix_len=5):
    all_token_attns = []
    patch_start = prefix_len + 1
    patch_end = patch_start + 196

    for step_attns in attentions:
        n_layers = len(step_attns)
        l_start = min(12, n_layers // 2)
        l_end = min(20, n_layers)

        mid_layers = torch.stack([layer[0][:, -1, :] for layer in step_attns[l_start:l_end]])
        head_mean = mid_layers.mean(dim=(0, 1))
        patch_attn = head_mean[patch_start:patch_end]
        all_token_attns.append(patch_attn)

    avg_patch_attn = torch.stack(all_token_attns).mean(dim=0)
    heatmap_14x14 = avg_patch_attn.reshape(14, 14).cpu().float().numpy()
    heatmap_14x14 = (heatmap_14x14 - heatmap_14x14.min()) / (
        heatmap_14x14.max() - heatmap_14x14.min() + 1e-8
    )

    orig_img = cv2.imread(img_path)
    if orig_img is None:
        raise FileNotFoundError(f"Nie znaleziono obrazu: {img_path}")

    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    orig_img = cv2.resize(orig_img, (224, 224))
    heatmap_resized = cv2.resize(heatmap_14x14, (224, 224), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = cv2.GaussianBlur(heatmap_resized, (15, 15), 0)
    heatmap_resized[heatmap_resized < 0.05] = 0
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_img, 0.6, heatmap_colored, 0.4, 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(orig_img)
    axes[0].set_title("Oryginalne zdjęcie", fontweight='bold')
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title("Heatmapa", fontweight='bold')
    axes[1].axis("off")

    plt.tight_layout()
    return fig
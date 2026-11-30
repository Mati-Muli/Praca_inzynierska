import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import REPORTS_CSV, PROBE_LABELS, ZS_NAME, mesh_to_labels

OUTPUT_PLOT = "E:/Praca_inzynierska/data/unbalanced_top_classes.png"

DISPLAY_NAMES = {
    lbl: ZS_NAME.get(lbl, lbl).capitalize()
    for lbl in PROBE_LABELS
}


def main():
    df = pd.read_csv(REPORTS_CSV)
    total_reports = len(df)
    mesh_series = df["MeSH"].fillna("").astype(str).str.lower()
    normal_mask = mesh_series.str.contains(r"\bnormal\b", regex=True)
    normal_val = int(normal_mask.sum())
    label_matrix = np.array([mesh_to_labels(m) for m in df["MeSH"]], dtype=int)
    pathology_counts = {
        DISPLAY_NAMES[lbl]: int(label_matrix[:, i].sum())
        for i, lbl in enumerate(PROBE_LABELS)
    }

    sorted_pathologies = dict(
        sorted(pathology_counts.items(), key=lambda x: x[1], reverse=True)
    )

    print(f"Łączna liczba raportów w zbiorze: {total_reports}")
    print(f"Normal: {normal_val} ({normal_val / total_reports * 100:.2f}%)")
    print(f"Pozostałe (z patologiami / inne): {total_reports - normal_val} ({(total_reports - normal_val) / total_reports * 100:.2f}%)\n")
    print("Rozkład 12 najważniejszych patologii (bez balansowania):")
    for name, cnt in sorted_pathologies.items():
        print(f"  {name:<20}: {cnt:>4} ({cnt / total_reports * 100:.2f}%)")

    labels = ["Normal"] + list(sorted_pathologies.keys())
    values = [normal_val] + list(sorted_pathologies.values())

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(labels))
    width = 0.7
    colors = ["#2ECC71"] + ["#E74C3C"] * (len(labels) - 1)
    rects = ax.bar(x, values, width, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Liczba wystąpień", fontsize=15, fontweight="bold")
    ax.set_title(
        "Rozkład etykiet w zbiorze Indiana University Chest X-Ray",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=13, fontweight="bold")

    for rect in rects:
        height = rect.get_height()
        if height > 0:
            ax.annotate(
                f"{int(height)}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )

    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.xaxis.grid(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300, bbox_inches="tight")
    print(f"\nWykres zapisano w: {OUTPUT_PLOT}")
    plt.show()


if __name__ == "__main__":
    main()
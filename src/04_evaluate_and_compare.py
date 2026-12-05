# Unified Evaluation and Model Comparison Table/Chart
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"


def main():
    with open(OUTPUTS_DIR / "scratch_results.json", "r", encoding="utf-8") as f:
        scratch = json.load(f)
    with open(OUTPUTS_DIR / "pretrained_results.json", "r", encoding="utf-8") as f:
        pretrained = json.load(f)

    rows = [
        {
            "Model": "From-Scratch CNN (Baseline)",
            "Params": scratch["baseline"]["params"],
            "Epochs": scratch["baseline"]["epochs_run"],
            "Test Loss": round(scratch["baseline"]["metrics"]["test_loss"], 4),
            "Test Accuracy (%)": round(scratch["baseline"]["metrics"]["test_accuracy"] * 100, 2),
            "Macro F1 (%)": round(scratch["baseline"]["metrics"]["macro_f1"] * 100, 2),
        },
        {
            "Model": "From-Scratch CNN (Modified)",
            "Params": scratch["modified"]["params"],
            "Epochs": scratch["modified"]["epochs_run"],
            "Test Loss": round(scratch["modified"]["metrics"]["test_loss"], 4),
            "Test Accuracy (%)": round(scratch["modified"]["metrics"]["test_accuracy"] * 100, 2),
            "Macro F1 (%)": round(scratch["modified"]["metrics"]["macro_f1"] * 100, 2),
        },
        {
            "Model": "MobileNetV2 (Stage 1: Frozen)",
            "Params": pretrained["stage1"]["params"],
            "Epochs": pretrained["stage1"]["epochs_run"],
            "Test Loss": round(pretrained["stage1"]["metrics"]["test_loss"], 4),
            "Test Accuracy (%)": round(pretrained["stage1"]["metrics"]["test_accuracy"] * 100, 2),
            "Macro F1 (%)": round(pretrained["stage1"]["metrics"]["macro_f1"] * 100, 2),
        },
        {
            "Model": "MobileNetV2 (Stage 2: Fine-Tuned)",
            "Params": pretrained["stage2"]["params"],
            "Epochs": pretrained["stage2"]["epochs_run"],
            "Test Loss": round(pretrained["stage2"]["metrics"]["test_loss"], 4),
            "Test Accuracy (%)": round(pretrained["stage2"]["metrics"]["test_accuracy"] * 100, 2),
            "Macro F1 (%)": round(pretrained["stage2"]["metrics"]["macro_f1"] * 100, 2),
        },
    ]

    df = pd.DataFrame(rows)
    print("\n=== FINAL MODEL COMPARISON TABLE ===")
    print(df.to_string(index=False))
    df.to_csv(OUTPUTS_DIR / "final_comparison.csv", index=False)

    # Bar chart comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    w = 0.35
    b1 = ax.bar(x - w / 2, df["Test Accuracy (%)"], w, label="Test Accuracy (%)", color="#2b7bba")
    b2 = ax.bar(x + w / 2, df["Macro F1 (%)"], w, label="Macro F1-Score (%)", color="#2ca02c")
    ax.axhline(90.0, color="red", linestyle="--", linewidth=1.2, label="Target Threshold (90%)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=12, ha="right", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Model Comparison: Test Accuracy & Macro F1-Score")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.4)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "final_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison chart -> {OUTPUTS_DIR / 'final_comparison.png'}")


if __name__ == "__main__":
    main()

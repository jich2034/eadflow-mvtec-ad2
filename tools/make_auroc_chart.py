import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"

# スクリプト自身の位置からプロジェクトルートの docs/auroc_progression.png を自動指定
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(BASE_DIR, "docs", "auroc_progression.png")

def create_auroc_chart(save_path=DEFAULT_OUT):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    phases = [
        "1. Baseline\n(No Aug / Naive Stitch)",
        "2. Post-Processing\n(32px Trim + ROI)",
        "3. Robust Stage 2\n(Crop + Brightness)",
        "4. Robust Stage 3\n(Global Context 256ch)",
        "5. Final Hybrid Fusion\n(Stage 2 + Stage 3)"
    ]

    auroc_regular = [0.6833, 0.7833, 0.9333, 0.9333, 0.9417]  # Standard (regular)
    auroc_all     = [0.6227, 0.7019, 0.8560, 0.8891, 0.8574]  # All conditions (shifts & lighting)

    x = np.arange(len(phases))
    width = 0.34

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=200)

    # Bar plots
    rects1 = ax.bar(x - width/2, auroc_regular, width, label="Standard Condition (regular only)",
                    color="#2B6CB0", edgecolor="#1A365D", linewidth=1.2, zorder=3)
    rects2 = ax.bar(x + width/2, auroc_all, width, label="All Conditions (incl. shifts, over/underexposure)",
                    color="#319795", edgecolor="#234E52", linewidth=1.2, zorder=3)

    # Progression trend lines
    ax.plot(x - width/2, auroc_regular, color="#1A365D", marker="o", markersize=6, linewidth=1.5, linestyle="--", zorder=4)
    ax.plot(x + width/2, auroc_all, color="#234E52", marker="s", markersize=6, linewidth=1.5, linestyle="--", zorder=4)

    # Value labels on bars
    for i, rect in enumerate(rects1):
        h = rect.get_height()
        is_best = (i == len(rects1) - 1)
        ax.annotate(f"{h:.4f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=9.5 if not is_best else 10.5,
                    fontweight="bold",
                    color="#C53030" if is_best else "#1A365D")

    for i, rect in enumerate(rects2):
        h = rect.get_height()
        is_peak = i in (3, 4)
        ax.annotate(f"{h:.4f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=9.0 if not is_peak else 9.8,
                    fontweight="bold" if is_peak else "normal",
                    color="#234E52")

    # Improvement highlight callout
    ax.annotate("Standard Regular: +0.2584 Gain\n(0.6833 -> 0.9417)",
                xy=(4 - width/2, 0.9417), xytext=(2.4, 0.985),
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="#C53030",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor="#FEB2B2", lw=1.2),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", color="#C53030", lw=1.5),
                zorder=5)

    # Axes, Grid, and Title
    ax.set_ylabel("Image-level AUROC", fontsize=11.5, fontweight="bold", color="#1A202C")
    ax.set_title("Step-by-Step Anomaly Detection Performance Progression (Image AUROC)\nMVTec AD 2 sheet_metal (test_public: 114 images)",
                 fontsize=13, fontweight="bold", color="#1A202C", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=9.2, fontweight="bold", color="#2D3748")
    ax.set_ylim(0.50, 1.05)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper left", frameon=True, facecolor="#F7FAFC", edgecolor="#CBD5E0", fontsize=10)

    # Footer note
    ax.text(0.99, 0.03, "* Final Hybrid Model Pixel-level AUROC (All Conditions): 0.8049  |  Regular F1-score: 0.9655",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, color="#4A5568", style="italic")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    create_auroc_chart()

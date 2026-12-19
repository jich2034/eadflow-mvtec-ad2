import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams["font.family"] = "DejaVu Sans"

def draw_box(ax, x, y, w, h, title, desc="", bg="#FFFFFF", edge="#2C3E50"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=bg, edgecolor=edge, linewidth=1.8, zorder=3
    )
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.66, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1A252F", zorder=4)
    if desc:
        ax.text(x + w/2, y + h*0.28, desc, ha="center", va="center",
                fontsize=8.5, color="#34495E", zorder=4)

def draw_arrow(ax, x1, y1, x2, y2, color="#34495E"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.8, color=color),
                zorder=2)

def generate_english_pipeline(out_path="docs/pipeline_diagram.png"):
    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Multi-Scale EADFlow Anomaly Detection Pipeline (MVTec AD 2: sheet_metal)",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#1A252F")

    # Training Phase
    ax.add_patch(patches.FancyBboxPatch((0.02, 0.56), 0.96, 0.35, boxstyle="round,pad=0.01",
                                        facecolor="#EBF5FB", edgecolor="#2980B9", lw=2, ls="--"))
    ax.text(0.035, 0.885, "1. Robust Training Phase (Normal Images Only | GTX 1050 Ti 4GB VRAM)",
            ha="left", va="center", fontsize=11.5, fontweight="bold", color="#1F618D")

    draw_box(ax, 0.04, 0.64, 0.16, 0.18, "Train Images\n(train/good)", "4224 x 1056 px\n137 Good Samples", "#FFFFFF", "#2980B9")
    draw_box(ax, 0.24, 0.64, 0.18, 0.18, "Robust Augmentation", "Random Crop (256x256)\nBrightness +/-15% + Flip", "#D6EAF8", "#2980B9")
    draw_box(ax, 0.46, 0.64, 0.18, 0.18, "VGG16_GAP\n(Frozen / eval)", "Stage 2: 128ch (64x64)\nStage 3: 256ch (32x32)", "#E8DAEF", "#8E44AD")
    draw_box(ax, 0.68, 0.64, 0.28, 0.18, "EADFlow Training\n(Neck + 8-Block FlowHead)", "FDEAM + FLG Attn + BN2d\nBounded exp(tanh) -> N(0, I)", "#FCF3CF", "#D4AC0D")

    draw_arrow(ax, 0.20, 0.73, 0.24, 0.73)
    draw_arrow(ax, 0.42, 0.73, 0.46, 0.73)
    draw_arrow(ax, 0.64, 0.73, 0.68, 0.73)

    # Inference Phase
    ax.add_patch(patches.FancyBboxPatch((0.02, 0.05), 0.96, 0.46, boxstyle="round,pad=0.01",
                                        facecolor="#F4F6F7", edgecolor="#566573", lw=2))
    ax.text(0.035, 0.48, "2. High-Resolution Inference & Multi-Scale Fusion Phase",
            ha="left", va="center", fontsize=11.5, fontweight="bold", color="#2C3E50")

    draw_box(ax, 0.04, 0.21, 0.14, 0.18, "Test Image\n(Domain Shifts)", "4224 x 1056 px\nReflect Pad (32px)", "#FFFFFF", "#566573")
    draw_box(ax, 0.22, 0.30, 0.19, 0.13, "Stage 2 (128ch)", "Fine Scratch Localization\nTrim 32px -> Stitch 192x192", "#E8F8F5", "#16A085")
    draw_box(ax, 0.22, 0.11, 0.19, 0.13, "Stage 3 (256ch)", "Global Texture Suppression\nTrim 32px -> Stitch 192x192", "#E8F8F5", "#16A085")
    draw_box(ax, 0.45, 0.21, 0.17, 0.18, "Hybrid Fusion", "Norm Scale + Add/Mul\nGaussian Blur (sigma=4.0)", "#FEF9E7", "#F39C12")
    draw_box(ax, 0.66, 0.21, 0.15, 0.18, "Dynamic ROI &\nRegion Energy", "Otsu Mask (erode=50)\nExcess Area x Intensity", "#FDEDEC", "#C0392B")
    draw_box(ax, 0.84, 0.21, 0.12, 0.18, "Final Output", "OK / NG Decision\nBBox + Mask + CSV", "#FADBD8", "#922B21")

    ax.annotate("Trained Weights (Stage 2 & 3)", xy=(0.315, 0.44), xytext=(0.82, 0.63),
                ha="center", va="center", fontsize=8.5, fontweight="bold", color="#8E44AD",
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#8E44AD", ls=":", connectionstyle="arc3,rad=-0.12"))

    draw_arrow(ax, 0.18, 0.32, 0.22, 0.365)
    draw_arrow(ax, 0.18, 0.28, 0.22, 0.175)
    draw_arrow(ax, 0.41, 0.365, 0.45, 0.32)
    draw_arrow(ax, 0.41, 0.175, 0.45, 0.28)
    draw_arrow(ax, 0.62, 0.30, 0.66, 0.30)
    draw_arrow(ax, 0.81, 0.30, 0.84, 0.30)

    ax.text(0.5, 0.075,
            "Benchmark (test_public):  Regular Image AUROC = 0.9417 (F1 = 0.9655)  |  All Conditions AUROC = 0.8574  |  Pixel AUROC = 0.8049",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1A252F",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#D5F5E3", edgecolor="#27AE60", lw=1.5))

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    generate_english_pipeline()


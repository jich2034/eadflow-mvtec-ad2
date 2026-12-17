import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Windows環境向けの日本語フォント自動設定
font_candidates = ["Meiryo", "Yu Gothic", "MS Gothic", "Noto Sans CJK JP"]
for font_name in font_candidates:
    if any(font_name.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break

def create_auroc_chart(save_path="auroc_progression.png"):
    # 実験フェーズと実測データ
    phases = [
        "1. 初期ベースライン\n(拡張なし・単純結合)",
        "2. 後処理最適化\n(外周カット+動的ROI)",
        "3. 再学習 (Stage 2)\n(RandomCrop+輝度拡張)",
        "4. 再学習 (Stage 3)\n(広域文脈 256ch)",
        "5. 最終融合モデル\n(Stage 2 + Stage 3)"
    ]

    auroc_regular = [0.6833, 0.7833, 0.9333, 0.9333, 0.9417]  # 標準条件 (regular)
    auroc_all     = [0.6227, 0.7019, 0.8560, 0.8891, 0.8574]  # 全条件 (shift/露光含む)

    x = np.arange(len(phases))
    width = 0.34

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=200)

    # 棒グラフの描画
    rects1 = ax.bar(x - width/2, auroc_regular, width, label="標準条件 (regular のみ)",
                    color="#2B6CB0", edgecolor="#1A365D", linewidth=1.2, zorder=3)
    rects2 = ax.bar(x + width/2, auroc_all, width, label="全条件 (位置ズレ・過露光・露光不足含む)",
                    color="#319795", edgecolor="#234E52", linewidth=1.2, zorder=3)

    # 推移を強調する折れ線オーバーレイ
    ax.plot(x - width/2, auroc_regular, color="#1A365D", marker="o", markersize=6, linewidth=1.5, linestyle="--", zorder=4)
    ax.plot(x + width/2, auroc_all, color="#234E52", marker="s", markersize=6, linewidth=1.5, linestyle="--", zorder=4)

    # 棒の上部に数値を表示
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
        is_peak = (i in [3, 4])
        ax.annotate(f"{h:.4f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=9.0 if not is_peak else 9.8,
                    fontweight="bold" if is_peak else "normal",
                    color="#234E52")

    # ベースラインからの伸び幅アノテーション（+0.2584）
    ax.annotate("標準条件: +0.2584 大幅向上\n(0.6833 → 0.9417)",
                xy=(4 - width/2, 0.9417), xytext=(2.4, 0.985),
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="#C53030",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor="#FEB2B2", lw=1.2),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", color="#C53030", lw=1.5),
                zorder=5)

    # 軸・グリッド・タイトル設定
    ax.set_ylabel("Image-level AUROC", fontsize=11.5, fontweight="bold", color="#1A202C")
    ax.set_title("段階的改善による異常検知精度（Image AUROC）の推移\nMVTec AD2 sheet_metal (test_public: 114枚)",
                 fontsize=13.5, fontweight="bold", color="#1A202C", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=9.5, fontweight="bold", color="#2D3748")
    ax.set_ylim(0.50, 1.05)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 凡例
    ax.legend(loc="upper left", frameon=True, facecolor="#F7FAFC", edgecolor="#CBD5E0", fontsize=10)

    # 右下にPixel AUROCの補足注記
    ax.text(0.99, 0.03, "※最終融合モデルの Pixel-level AUROC (全条件): 0.8049",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#4A5568", style="italic")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"AUROC比較グラフを保存しました: {save_path}")

if __name__ == "__main__":
    create_auroc_chart("auroc_progression.png")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm

# Windows環境向けの日本語フォント自動設定
font_candidates = ["Meiryo", "Yu Gothic", "MS Gothic", "Noto Sans CJK JP"]
for font_name in font_candidates:
    if any(font_name.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break

def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#FFFFFF", edgecolor="#2C3E50", title_color="#1A252F", lw=1.8):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8.5, color="#34495E", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color, zorder=4)

def draw_arrow(ax, x1, y1, x2, y2, text="", color="#34495E"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.8, color=color),
        zorder=2
    )
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.018, text, ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=color, zorder=5)

def create_pipeline_diagram(save_path="pipeline_diagram.png"):
    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 全体タイトル
    ax.text(0.5, 0.965, "高解像度板金画像（4224×1056）向け マルチスケール異常検知パイプライン",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#1A252F")

    # ==========================================
    # 上段：学習フェーズ (Training Phase)
    # ==========================================
    train_bg = patches.FancyBboxPatch(
        (0.02, 0.56), 0.96, 0.36,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#EBF5FB", edgecolor="#2980B9", linewidth=2.0, linestyle="--", zorder=1
    )
    ax.add_patch(train_bg)
    ax.text(0.035, 0.895, "【1. 学習フェーズ】 正常画像のみによる分布学習（GTX 1050 Ti / VRAM 4GB 最適化）",
            ha="left", va="center", fontsize=11.5, fontweight="bold", color="#1F618D")

    draw_box(ax, 0.04, 0.65, 0.16, 0.17,
             "正常学習画像\n(train/good)", "4224 × 1056 px\n(137枚)",
             facecolor="#FFFFFF", edgecolor="#2980B9")

    draw_box(ax, 0.24, 0.65, 0.18, 0.17,
             "ロバストパッチ抽出\n& データ拡張", "ランダムクロップ(256×256)\n輝度変動(0.15) + 反転",
             facecolor="#D6EAF8", edgecolor="#2980B9")

    draw_box(ax, 0.46, 0.65, 0.18, 0.17,
             "軽量特徴抽出器\n(VGG16_GAP 凍結)", "Stage 2 (128ch, 64×64)\nStage 3 (256ch, 32×32)",
             facecolor="#E8DAEF", edgecolor="#8E44AD")

    draw_box(ax, 0.68, 0.65, 0.28, 0.17,
             "EADFlow 異常検知モデル学習\n(Neck + 8段 FlowHead)",
             "FDEAM(周波数) + FLG(Attention) + BN\n有界スケール(exp·tanh)で正規分布 N(0,1)へ写像",
             facecolor="#FCF3CF", edgecolor="#D4AC0D")

    draw_arrow(ax, 0.20, 0.735, 0.24, 0.735)
    draw_arrow(ax, 0.42, 0.735, 0.46, 0.735)
    draw_arrow(ax, 0.64, 0.735, 0.68, 0.735)

    # ==========================================
    # 下段：推論・後処理フェーズ (Inference Phase)
    # ==========================================
    infer_bg = patches.FancyBboxPatch(
        (0.02, 0.04), 0.96, 0.47,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F4F6F7", edgecolor="#566573", linewidth=2.0, zorder=1
    )
    ax.add_patch(infer_bg)
    ax.text(0.035, 0.485, "【2. 推論・後処理フェーズ】 境界ノイズ除去 ＆ マルチスケール融合判定",
            ha="left", va="center", fontsize=11.5, fontweight="bold", color="#2C3E50")

    draw_box(ax, 0.04, 0.21, 0.14, 0.18,
             "テスト画像入力\n(未知・変動含む)", "4224 × 1056 px\n鏡面パディング(32px)",
             facecolor="#FFFFFF", edgecolor="#566573")

    # 並列2ブランチ（Stage 2 & Stage 3）
    draw_box(ax, 0.22, 0.30, 0.19, 0.13,
             "Stage 2 推論 (128ch)", "細線傷の高精細位置特定\n外周32pxカット→192×192結合",
             facecolor="#E8F8F5", edgecolor="#16A085")

    draw_box(ax, 0.22, 0.11, 0.19, 0.13,
             "Stage 3 推論 (256ch)", "広域文脈による背景抑制\n外周32pxカット→192×192結合",
             facecolor="#E8F8F5", edgecolor="#16A085")

    draw_box(ax, 0.45, 0.21, 0.17, 0.18,
             "マルチスケール\nハイブリッド融合", "正常基準スケーリング\n加算 + 乗算融合 + 平滑化",
             facecolor="#FEF9E7", edgecolor="#F39C12")

    draw_box(ax, 0.66, 0.21, 0.15, 0.18,
             "動的 ROI ＆\n領域エネルギー算出", "Otsu反転二値化(erode=50)\n閾値超過面積×強度の積分",
             facecolor="#FDEDEC", edgecolor="#C0392B")

    draw_box(ax, 0.84, 0.21, 0.12, 0.18,
             "最終出力", "・OK / NG 判定\n・欠陥赤枠描画\n・二値マスクCSV",
             facecolor="#FADBD8", edgecolor="#922B21", title_color="#922B21")

    # 学習モデルから推論ブランチへの重み受け渡し矢印
    ax.annotate(
        "学習済み重み (Stage 2 / Stage 3)", xy=(0.315, 0.44), xytext=(0.82, 0.64),
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#8E44AD",
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.6,
                        color="#8E44AD", linestyle=":", connectionstyle="arc3,rad=-0.12"),
        zorder=5
    )

    draw_arrow(ax, 0.18, 0.32, 0.22, 0.365)
    draw_arrow(ax, 0.18, 0.28, 0.22, 0.175)
    draw_arrow(ax, 0.41, 0.365, 0.45, 0.32)
    draw_arrow(ax, 0.41, 0.175, 0.45, 0.28)
    draw_arrow(ax, 0.62, 0.30, 0.66, 0.30)
    draw_arrow(ax, 0.81, 0.30, 0.84, 0.30)

    # 下部フッター（達成精度のハイライト）
    ax.text(0.5, 0.065,
            "達成精度 (MVTec AD2 sheet_metal test_public):  標準条件 Image AUROC = 0.9417  |  全条件 Image AUROC = 0.8574  |  Pixel AUROC = 0.8049",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1A252F",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#D5F5E3", edgecolor="#27AE60", lw=1.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"システム全体フロー図を保存しました: {save_path}")

if __name__ == "__main__":
    create_pipeline_diagram("pipeline_diagram.png")

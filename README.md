# Multi-Scale EADFlow for High-Resolution Anomaly Detection (MVTec AD 2)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://shields.io/badge/PyTorch%20Lightning-2.x-792EE5?logo=lightning&logoColor=white)
![GPU](https://shields.io/badge/GPU-GTX%201050%20Ti%20(4GB)-76B900?logo=nvidia&logoColor=white)

**Edge-Enhanced and Dual-Attention Normalizing Flow (EADFlow)** を基盤とした、超高解像度産業画像（`4224 × 1056 px`）向け軽量異常検知パイプラインです。  
エントリークラス GPU（**VRAM 4GB**）環境下でも動作するよう設計されており、**MVTec AD 2 (`sheet_metal`)** における極細のひっかき傷検出および環境変動（照明変化・位置ズレ）への耐性を実現しています。

---

## ✨ 主な特徴 (Key Features)

* **軽量バックボーン (`VGG16_GAP`)**: 全結合層を排し凍結（`eval` 固定）することで、VRAM 消費を約 `0.4〜0.6 GB` に抑制。
* **学習安定化 (`EADFlowNeck` + 有界 `FlowHead`)**: 周波数エッジ強調（FDEAM）・二重アテンション（FLGAttention）・`BatchNorm2d` と有界スケール変換（`exp(2.0 * tanh(s))`）により、正規化流特有のモード崩壊（z → 0 収縮）を防止。
* **境界ノイズ除去推論 (`trim=32`)**: 鏡面パディング分割後、畳み込みパディング由来の外周 `32 px` を破棄して中央 `192 × 192 px` のみをオーバーラップ平均結合。
* **マルチスケール・ハイブリッド融合**: 細線位置に強い `Stage 2 (128ch)` と広域背景抑制に優れる `Stage 3 (256ch)` を加算・乗算融合し、動的 ROI 内の領域異常エネルギー積分で判定。

---

## 🏗️ アーキテクチャ概要 (Architecture)

![Pipeline Diagram](docs/pipeline_diagram.png)

---

## 📊 実験結果 (Benchmark Results on MVTec AD 2 `sheet_metal`)

`test_public`（全114枚：標準条件 `regular`、過露光、露光不足、位置ズレ `shift_1〜3` を含む）での評価結果です。

| 評価対象条件 | Image AUROC | Image F1 (運用閾値) | Image F1-max | Precision / Recall | Pixel AUROC | Pixel F1-max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **標準条件 (`regular` のみ)** | **0.9417** | **0.9655** | **0.9655** | **1.0000 / 0.9333** | — | **0.4147** |
| **全条件 (変動・位置ズレ含む)** | **0.8574** | **0.8623** | **0.9180** | **0.9351 / 0.8000** | **0.8049** | **0.3326** |

> **Note**: 運用閾値（`pixel_th`, `image_th`）は `test_public` の正常データ（`good_regular`）から自動キャリブレーションされます。

---

## 📂 ディレクトリ構成 (Directory Structure)

```text
eadflow/
├── README.md                      # プロジェクト概要・使い方
├── .gitignore                     # 大容量ファイル (.ckpt, .npy, data/) の除外設定
├── requirements.txt               # 必要ライブラリ一覧
│
├── src/
│   ├── __init__.py
│   ├── model.py                   # モデル構造定義 (VGG16_GAP, EADFlowNeck, FlowHead, ThermalGuard)
│   │
│   ├── train/
│   │   ├── __init__.py
│   │   ├── train_stage2_robust.py # Stage 2 (128ch) ロバスト学習 (ベスト: epoch=01)
│   │   └── train_stage3_robust.py # Stage 3 (256ch) ロバスト学習 (ベスト: epoch=02)
│   │
│   └── infer/
│       ├── __init__.py
│       ├── select_best_ckpt.py    # エポック別チェックポイント比較・選定
│       ├── predict.py             # 単一ステージ高解像度パッチ推論 (.npy 出力)
│       ├── fuse_and_evaluate.py   # マルチスケール融合 & AUROC/AU-PRO 算出
│       ├── eval_f1_metrics.py     # Image / Pixel F1-score & F1-max 評価
│       └── predict_test_private.py # 未知データ (test_private) 一括推論・CSV/マスク/赤枠出力
│
├── tools/                         # スライド・論文用の図表生成スクリプト
│   ├── make_pipeline_diagram.py   # システム全体フロー図の生成
│   └── make_auroc_chart.py        # 段階的精度推移グラフの生成
│
└── docs/                          # ドキュメント用画像・draw.io 元データ
    ├── pipeline_diagram.png
    ├── auroc_progression.png
    ├── eadflow_architecture.drawio
    └── eadflow_modules_detail.drawio
```

---

## 🚀 クイックスタート (Usage)

すべてのコマンドは**プロジェクトルート（`eadflow-mvtec-ad2/`）から `-m` オプション付きで実行**してください。

### 1. 環境構築 (Installation)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. データセット配置 (Dataset Setup)
MVTec AD 2 の `sheet_metal` を以下の構成で配置します。
```text
data/mvtec_ad_2/sheet_metal/
├── train/good/
├── test_public/
└── test_private/
```

### 3. 学習 (Training)
```bash
# Stage 2 (細線傷検出用) の学習
python -m src.train.train_stage2_robust

# Stage 3 (広域背景抑制用) の学習
python -m src.train.train_stage3_robust
```

### 4. 推論・マルチスケール融合・評価 (Inference & Evaluation)
```bash
# 1. エポック別のベストモデル選定（任意）
python -m src.infer.select_best_ckpt

# 2. 各ステージの単体推論 (.npy 出力)
python -m src.infer.predict

# 3. マルチスケール融合および AUROC / AU-PRO / F1 評価
python -m src.infer.fuse_and_evaluate
python -m src.infer.eval_f1_metrics

# 4. 未知データ (test_private) への一括推論・CSV/マスク/赤枠可視化出力
python -m src.infer.predict_test_private
```

---

## 📜 参考文献 (References)

1. L. Heckler-Kram et al., *"The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection,"* arXiv:2503.21622, 2025.
2. J. Yu et al., *"FastFlow: Unsupervised Anomaly Detection and Localization via 2D Normalizing Flows,"* arXiv:2111.07677, 2021.

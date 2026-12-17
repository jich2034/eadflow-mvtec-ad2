#!/usr/bin/env python
# coding: utf-8

# 必要ライブラリのインポート
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.fft as fft
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from torchmetrics.functional import peak_signal_noise_ratio as psnr_func
from torchmetrics.functional import structural_similarity_index_measure as ssim
from lightning.pytorch.callbacks import ModelCheckpoint

from src.vgg16 import VGG16_GAP

import time
import pynvml
import lightning as L

# --- GPU温度監視＋自動休憩 ---
class ThermalGuardCallback(L.Callback):
    def __init__(self, target_temp=75):
        super().__init__()
        self.target_temp = target_temp
        self.gpu_handle = None
        self.has_nvml = False

    def setup(self, trainer, pl_module, stage=None):
        """学習開始時にNVIDIA GPU (GTX 1050 Ti) を自動検出"""
        try:
            pynvml.nvmlInit()
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                if "1050" in name or "NVIDIA" in name.upper():
                    self.gpu_handle = handle
                    self.has_nvml = True
                    print(f"温度監視GPUを特定しました: [{i}] {name} (目標上限: {self.target_temp}℃)")
                    break
        except Exception as e:
            print(f"GPU温度監視の初期化失敗（固定休憩で動作）: {e}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """勾配累積による実際の重み更新が終わった直後に温度をチェック"""
        if (batch_idx + 1) % trainer.accumulate_grad_batches != 0:
            return

        if not self.has_nvml:
            time.sleep(0.8)
            return

        temp = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)

# GTX 1050 Tiで長時間の機械学習を行う場合、75℃以下を目指すのが理想
#
# 温度帯    状態・評価     対応の目安
# 65℃〜    理想的・安全   長時間（数時間〜数日）連続で回しても安心な温度です
# 75℃
#
# 76℃〜    許容範囲       性能低下は起きませんが、数日回すならもう少し冷やしたい温度です
# 82℃
#
# 83℃〜    注意が必要     デフォルトの温度上限（83℃）に達し、計算速度が落ち始めます
# 88℃
#
# 89℃以上  危険（要対策） 熱劣化や故障のリスクが高いため対策が必須です
#

        # 🌟 75℃制限用の4段階ブレーキ
        if temp < self.target_temp - 4:       # 71℃未満：全力稼働
            sleep_sec = 0.05
        elif temp < self.target_temp:         # 71〜74℃：早めに軽く息継ぎして75℃到達を防ぐ
            sleep_sec = 0.6
        elif temp < self.target_temp + 3:     # 75〜77℃：しっかり休憩して75℃未満へ戻す
            sleep_sec = 1.8
        else:                                 # 78℃以上：緊急冷却モードで長めに休む
            sleep_sec = 3.5

        time.sleep(sleep_sec)

        # プログレスバーに現在のGPU温度と休憩時間を表示
        #trainer.progress_bar_metrics["GPU"] = f"{temp}C({sleep_sec}s)"
        pl_module.log("GPU_C", float(temp), prog_bar=True, on_step=True, on_epoch=False, logger=False)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx % 10 == 0 and self.has_nvml:
            temp = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            if temp >= self.target_temp:
                time.sleep(1.0)

    def teardown(self, trainer, pl_module, stage=None):
        """学習終了時に監視を安全に終了"""
        if self.has_nvml:
            pynvml.nvmlShutdown()

# エッジ強調モジュール (FDEAM) ---
class FDEAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 1),
            nn.ReLU(),
            nn.Conv2d(channels * 2, channels * 2, 1)
        )
        self.spatial_gate = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        # 周波数ドメイン処理
        x_fft = fft.rfft2(x, norm='ortho')
        x_freq = torch.cat([x_fft.real, x_fft.imag], dim=1)
        x_freq = self.freq_conv(x_freq)

        real, imag = torch.chunk(x_freq, 2, dim=1)
        x_ifft = fft.irfft2(torch.complex(real, imag), s=x.shape[-2:], norm='ortho')

        # 空間ゲート
        gate = torch.sigmoid(self.spatial_gate(x))
        return x * gate + x_ifft * (1 - gate)

# アテンションモジュール (FLG) ---
class FLGAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.local_att(x) + x * self.global_att(x)

# 正規化流 (Affine Coupling Layer) ---
class AffineCouplingLayer(nn.Module):
    def __init__(self, channels, clamp=2.0):
        super().__init__()
        self.clamp = clamp
        mid_channels  = channels  // 2
        # 内部ネットワーク（sとtを生成）
        self.subnet = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(mid_channels, channels, 3, padding=1)
        )
        # ★ 初期状態では恒等変換（s_raw=0 -> scale=1.0, t=0）からスタートさせると学習が超安定する
        nn.init.zeros_(self.subnet[-1].weight)
        nn.init.zeros_(self.subnet[-1].bias)

    def forward(self, x, rev=False):
        x1, x2 = torch.chunk(x, 2, dim=1)
        out = self.subnet(x1)
        s_raw, t = torch.chunk(out, 2, dim=1)
        
        # ★ 修正：sigmoid(0〜1)ではなく、tanhで [-clamp, +clamp] に制限した指数変換を使う
        # これにより scale は [exp(-2.0), exp(+2.0)] = [0.135, 7.389] の範囲で拡大・縮小の両方が可能になる
        s_clamped = self.clamp * torch.tanh(s_raw)
        scale = torch.exp(s_clamped)
        if not rev:
            # 順変換 (x -> z)
            y2 = x2 * scale + t
            # log(exp(s_clamped)) = s_clamped なので数値計算も非常に正確・高速
            log_det = torch.sum(s_clamped, dim=[1, 2, 3])
        else:
            # 逆変換 (z -> x)
            y2 = (x2 - t) / scale
            log_det = -torch.sum(s_clamped, dim=[1, 2, 3])
        return torch.cat([x1, y2], dim=1), log_det


# FlowHead 関連クラス
class FlowHead(nn.Module):
    def __init__(self, channels, num_blocks=8):
        super().__init__()
        # AffineCouplingLayerをリストとして保持
        self.layers = nn.ModuleList([
            AffineCouplingLayer(channels) for _ in range(num_blocks)
        ])

    def forward(self, x, rev=False):
        total_log_det = 0

        if not rev:
            # 順方向のループ
            for layer in self.layers:
                x, log_det = layer(x, rev=False)
                total_log_det += log_det
                x = torch.flip(x, dims=[1]) # チャネルのシャッフル
        else:
            # 逆方向（復元時）は逆順で回す
            for layer in reversed(self.layers):
                x = torch.flip(x, dims=[1])
                x, log_det = layer(x, rev=True)
                total_log_det += log_det

        return x, total_log_det

# EADFlowNeck 関連クラス
class EADFlowNeck(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 周波数ドメイン・エッジ強調
        self.fdeam = FDEAM(in_channels)
        # 局所・広域アテンション
        self.flg = FLGAttention(in_channels)
        # ★ 追加：Neckの出力がゼロに潰れるのを防ぎ、Flowへ渡す分布のスケールを常に一定に保つ
        self.norm = nn.BatchNorm2d(in_channels)
    def forward(self, feature_map):
        # 周波数ドメインで特徴を整理
        x = self.fdeam(feature_map)
        # アテンションで重要な箇所を強調
        x = self.flg(x)
        x = self.norm(x)
        return x

## マルチスケール対応の EADFlowModule
#   Stage 1 (高解像度): 「超微細な傷」を狙うときは stage_idx=1 でインスタンス化
#   Stage 2 (中解像度): 情報の解像度と抽象度のバランスが良く、効果を確認しやすい デフォルト
#   Stage 3 (広域): 大きな「歪みや色ムラ」を狙うときは stage_idx=3 でインスタンス化
#   アンサンブル（最強）: 将来的に「Stage 1 + Stage 2」のスコアを足して精度を上げたいとき、同じクラスなのでコードの再利用が非常に楽

class EADFlowModule(L.LightningModule):
    def __init__(self, trained_vgg, stage_idx=2, lr=5e-5):
        super().__init__()
        self.save_hyperparameters(ignore=['trained_vgg'])

        # ステージごとの設定 (VGGの層番号, 出力チャネル数)
        configs = {
            1: {'layers': ['layer1', 'layer2'], 'ch': 64},
            2: {'layers': ['layer1', 'layer2', 'layer3', 'layer4'], 'ch': 128},
            3: {'layers': ['layer1', 'layer2', 'layer3', 'layer4', 'layer5', 'layer6', 'layer7'], 'ch': 256}
        }
        cfg = configs[stage_idx]
        in_ch = cfg['ch']

        # 特徴抽出器を属性名から動的に作成
        selected_modules = []
        for layer_name in cfg['layers']:
            # getattrで self.layer1 などを取得
            selected_modules.append(getattr(trained_vgg, layer_name))

        self.feature_extractor = nn.Sequential(*selected_modules)

        # 勾配固定
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()

        # Neck & Flow (各ステージのチャネル数に合わせて自動定義)
        self.neck = EADFlowNeck(in_channels=in_ch)
        self.flow_head = FlowHead(channels=in_ch, num_blocks=8)

        self.lr = lr

    def forward(self, x):
        # 推論用：異常スコア（負の対数尤度）を算出
        with torch.no_grad():
            feat = self.feature_extractor(x)

        x_processed = self.neck(feat)
        z, log_det = self.flow_head(x_processed)

        # 異常スコアの計算 (zの二乗和 - log_det)
        # 標準正規分布空間での「中心からの距離」をスコア化
        #log_prob = -0.5 * torch.sum(z**2, dim=1) + log_det
        #return -log_prob # 異常スコアマップ [B, 56, 56]

        # 可視化用にはz**2の和を返す（以前の議論に基づきlog_detは除外を推奨）
        score_map = torch.sum(z**2, dim=1)
        return score_map

    def training_step(self, batch, batch_idx):
        # 正常画像のみのバッチを想定
        images, _ = batch

        with torch.no_grad():
            feat = self.feature_extractor(images)

        # Neckを通す
        x_processed  = self.neck(feat)

        # Flowを通す
        z, log_det = self.flow_head(x_processed)

        # ★ 修正：全要素の合計(sum)ではなく、次元数(C*H*W)で割ってスケールを安定させる
        b, c, h, w = z.shape
        num_dims = c * h * w

        z_sq_mean = 0.5 * torch.sum(z**2, dim=[1, 2, 3]) / num_dims
        log_det_mean = log_det / num_dims

        loss = (z_sq_mean - log_det_mean).mean()

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/z_norm_mean", z_sq_mean.mean())  # ← 正常なら 0.5 付近に収束する！
        self.log("train/log_det_mean", log_det_mean.mean())
        return loss

    def configure_optimizers(self):
        # NeckとFlowHeadのパラメータのみ更新
        params = list(self.neck.parameters()) + list(self.flow_head.parameters())
        #return optim.Adam(params, lr=self.lr)
        return optim.Adam(params, lr=self.hparams.lr)

    def on_train_batch_start(self, batch, batch_idx):
        # 特徴抽出器を常に推論モードに固定
        self.feature_extractor.eval()

# ---------------------------------------------------------
# 1. 高解像度（4224x1056）対応 タイリングデータセット
# ---------------------------------------------------------
class MVTecAD2TiledDataset(Dataset):
    def __init__(self, root_dir, patch_size=256, stride=128):
        """
        Args:
            root_dir: MVTec AD 2 の 'sheet_metal' 等のデータセットパス
            patch_size: 256（標準入力サイズ）
            stride: 128（オーバーラップ率50%）
        """
        self.patch_size = patch_size
        self.stride = stride

        # 'train/good' フォルダ内から正常画像のみを取得
        self.image_paths = glob.glob(os.path.join(root_dir, "train", "good", "*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"画像が見つかりません。パスを確認してください: {root_dir}")

        # ImageNetの標準設定による正規化（VGG用）
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 1枚の大きな画像からすべてのパッチ位置を事前に計算してリスト化
        self.patches = []
        for img_path in self.image_paths:
            W, H = 4224, 1056  # 対象の元画像解像度

            for y in range(0, H - patch_size + 1, stride):
                for x in range(0, W - patch_size + 1, stride):
                    self.patches.append({
                        'path': img_path,
                        'x': x, 'y': y
                    })

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        p = self.patches[idx]
        img = Image.open(p['path']).convert('RGB')

        # 指定範囲の切り出し（クロップ）
        patch = img.crop((p['x'], p['y'], p['x'] + self.patch_size, p['y'] + self.patch_size))
        return self.transform(patch), 0  # 0は正常データを示すラベル


# ---------------------------------------------------------
# 2. VGG16の準備（事前学習済み重みのロード）
# ---------------------------------------------------------
def get_pretrained_vgg():
    """
    ImageNetで事前学習されたVGG16のfeatures部分をロードして返します
    """
    # torchvision標準の重みをロード
    #vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    vgg = VGG16_GAP(num_classes=1000)
    state_dict = torch.load(
        "./vgg16_gap_weights.pth", 
        map_location="cpu", 
        weights_only=True
    )
    vgg.load_state_dict(state_dict, strict=True)
    
    vgg.eval()
    for param in vgg.parameters():
        param.requires_grad = False

    return vgg


# ---------------------------------------------------------
# 3. メインの学習実行処理
# ---------------------------------------------------------
def train():
    # --- パスとハイパーパラメータの設定 ---
    DATA_ROOT = "data/mvtec_ad_2/sheet_metal"  # 元画像のフォルダを指定
    CHECKPOINT_DIR = "./checkpoints/sheet_metal"

    # --- GTX 1050 Ti (4GB) 向け バランス最適化設定 ---
    BATCH_SIZE = 16         # GPUメモリに応じて調整（12GB VRAMで 32~64程度が目安）
    NUM_WORKERS = 2          # データの読み込みに使用するコア数
    MAX_EPOCHS = 3          # タイリングによりデータが豊富になるため少なめで十分です
    STAGE_IDX = 2            # 2 = 中解像度ステージ

    # --- 1. データセット & データローダー ---
    train_dataset = MVTecAD2TiledDataset(root_dir=DATA_ROOT, patch_size=256, stride=128)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True, # ★ 4GBあればTrueにして高速化可能
        persistent_workers=True
    )
    print(f"正常画像の合計: {len(train_dataset.image_paths)} 枚")
    print(f"生成された総パッチ数: {len(train_dataset)} 枚")

    # --- 2. モデルのインスタンス化 ---
    vgg16 = get_pretrained_vgg()
    model = EADFlowModule(trained_vgg=vgg16, stage_idx=STAGE_IDX, lr=5e-5)
    model.lr = 5e-5          # lrエラー対策

    # --- 3. コールバック設定（'last.ckpt' の自動保存設定） ---
    checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_DIR,
        filename="epoch-{epoch:02d}",
        save_last=True,  # ★ これにより自動的に last.ckpt が保存されます
        every_n_epochs=1,
        save_top_k=-1  # すべてのエポックを個別に残す設定
    )

    thermal_guard = ThermalGuardCallback(target_temp=75)

    # --- 4. トレーナーの設定 & 学習開始 ---
    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[
            thermal_guard,
            checkpoint_callback
        ],
        accelerator="gpu",
        devices=1,
        precision="32-true",       # Pascal世代に最適なFP32
        accumulate_grad_batches=1  # BatchSize(4) × 4 = 擬似BatchSize(16)
    )

    trainer.fit(model, train_loader)


if __name__ == "__main__":
    train()


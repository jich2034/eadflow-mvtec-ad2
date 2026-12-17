import os
import glob
import random
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

from src.model import EADFlowModule, get_pretrained_vgg, ThermalGuardCallback

class MVTecAD2Stage2Dataset(Dataset):
    def __init__(self, root_dir, patch_size=256, patches_per_epoch=25000):
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch

        self.image_paths = sorted(glob.glob(os.path.join(root_dir, "train", "good", "*.png")))
        if not self.image_paths:
            raise FileNotFoundError(f"画像が見つかりません: {root_dir}")

        # ★ 傷のコントラスト差を消さないよう contrast は変えず、明るさ(brightness)と反転のみ適用
        self.transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.15, contrast=0.0),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return self.patches_per_epoch

    def __getitem__(self, idx):
        img_path = random.choice(self.image_paths)
        img = Image.open(img_path).convert('RGB')
        W, H = img.size

        # 板金領域 (X: 350〜3900) 内でのランダム切り出し（shift_1〜3 への完全耐性）
        x_min = 350
        x_max = max(x_min + 1, W - 320 - self.patch_size)
        x = random.randint(x_min, x_max)
        y = random.randint(0, H - self.patch_size)

        patch = img.crop((x, y, x + self.patch_size, y + self.patch_size))
        return self.transform(patch), 0

def train():
    DATA_ROOT = "./data/mvtec_ad_2/sheet_metal"
    CHECKPOINT_DIR = "./checkpoints/sheet_metal_stage2_robust"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    BATCH_SIZE = 12
    NUM_WORKERS = 4
    MAX_EPOCHS = 3
    STAGE_IDX = 2  # ★ 最も検出精度が高かった Stage 2 (128ch) を採用

    train_dataset = MVTecAD2Stage2Dataset(
        root_dir=DATA_ROOT,
        patch_size=256,
        patches_per_epoch=25000
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )

    vgg16 = get_pretrained_vgg()
    model = EADFlowModule(trained_vgg=vgg16, stage_idx=STAGE_IDX, lr=1e-4)
    model.lr = 1e-4

    checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_DIR,
        filename="stage2-epoch-{epoch:02d}",
        save_last=True,
        every_n_epochs=1,
        save_top_k=-1
    )

    thermal_guard = ThermalGuardCallback(target_temp=75)

    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[thermal_guard, checkpoint_callback],
        accelerator="gpu",
        devices=1,
        precision="32-true",
        accumulate_grad_batches=1
    )

    trainer.fit(model, train_loader)

if __name__ == "__main__":
    train()

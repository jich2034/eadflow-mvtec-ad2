import os
import glob
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# 学習スクリプトからモデル定義とVGGロード関数をインポート
from src.model import EADFlowModule, get_pretrained_vgg

def predict_full_image_trimmed(model, img_path, device, patch_size=256, trim=32, batch_size=16):
    """
    パッチ外周のパディングノイズ(trim=32px)を捨て、中央の信頼できる領域(192x192)だけで結合します。
    元画像の周囲は鏡面パディング(BORDER_REFLECT_101)で拡張し、画像端の偽陽性も防ぎます。
    """
    img_rgb = np.array(Image.open(img_path).convert('RGB'))
    H, W, _ = img_rgb.shape  # (1056, 4224)

    # 鏡面反射パディングで外周 trim 分だけ拡張（黒枠によるエッジ反応を防止）
    img_padded_np = cv2.copyMakeBorder(
        img_rgb, trim, trim, trim, trim, borderType=cv2.BORDER_REFLECT_101
    )
    img_padded = Image.fromarray(img_padded_np)
    Wp, Hp = img_padded.size

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 中央の有効サイズ (256 - 32*2 = 192)
    valid_size = patch_size - trim * 2
    stride = valid_size - 32  # 32pxずつ重ねて滑らかに結合 (stride=160)

    y_coords = list(range(0, Hp - patch_size + 1, stride))
    if y_coords[-1] != Hp - patch_size:
        y_coords.append(Hp - patch_size)

    x_coords = list(range(0, Wp - patch_size + 1, stride))
    if x_coords[-1] != Wp - patch_size:
        x_coords.append(Wp - patch_size)

    coords = [(x, y) for y in y_coords for x in x_coords]

    full_score_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i:i + batch_size]
            patches = [
                transform(img_padded.crop((x, y, x + patch_size, y + patch_size)))
                for x, y in batch_coords
            ]
            batch_tensor = torch.stack(patches).to(device)
            score_maps = model(batch_tensor)

            score_maps_resized = F.interpolate(
                score_maps.unsqueeze(1),
                size=(patch_size, patch_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(1).cpu().numpy()

            for (x, y), s_map in zip(batch_coords, score_maps_resized):
                # 外周 trim(32px) を捨てた中央部分だけを取り出す
                valid_s_map = s_map[trim:patch_size - trim, trim:patch_size - trim]
                full_score_map[y:y + valid_size, x:x + valid_size] += valid_s_map
                count_map[y:y + valid_size, x:x + valid_size] += 1.0

    full_score_map /= np.maximum(count_map, 1.0)
    return full_score_map, img_rgb

def save_heatmap_overlay(img_rgb, score_map, save_path, vmin=None, vmax=None):
    if vmin is None:
        vmin = score_map.min()
    if vmax is None:
        vmax = score_map.max()

    norm_map = np.clip((score_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
    heatmap_uint8 = (norm_map * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.6, heatmap_color, 0.4, 0)

    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image (4224 x 1056)")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"Trimmed Anomaly Heatmap (Max Score: {score_map.max():.2f})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def main():
    CKPT_PATH = "./checkpoints/sheet_metal_stage3_robust/stage3-epoch-epoch=02.ckpt"
    TEST_DIR = "./data/mvtec_ad_2/sheet_metal/test_public"
    OUTPUT_DIR = r"D:\results\sheet_metal_stage3_best"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vgg16 = get_pretrained_vgg()
    model = EADFlowModule.load_from_checkpoint(
        CKPT_PATH,
        trained_vgg=vgg16,
        strict=False
    )
    model.to(device)
    model.eval()

    test_images = sorted([
        p for p in glob.glob(os.path.join(TEST_DIR, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png")
    ])
    print(f"推論対象のテスト画像: {len(test_images)} 枚")

    for img_path in test_images:
        category = os.path.basename(os.path.dirname(img_path))
        filename = os.path.basename(img_path)

        score_map, img_rgb = predict_full_image_trimmed(
            model=model,
            img_path=img_path,
            device=device,
            patch_size=256,
            trim=32,
            batch_size=16
        )

        out_name = f"{category}_{filename}"
        np.save(os.path.join(OUTPUT_DIR, out_name.replace(".png", ".npy")), score_map)
        save_heatmap_overlay(
            img_rgb=img_rgb,
            score_map=score_map,
            save_path=os.path.join(OUTPUT_DIR, out_name)
        )
        print(f"完了: {out_name} | Max Score: {score_map.max():.2f} | Mean Score: {score_map.mean():.2f}")

if __name__ == "__main__":
    main()


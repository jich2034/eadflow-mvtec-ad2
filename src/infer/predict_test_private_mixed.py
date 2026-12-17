import os
import csv
import glob
import warnings
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Lightningのロード警告を非表示化
warnings.filterwarnings(
    "ignore",
    message="You are using `torch.load` with `weights_only=False`",
    category=FutureWarning
)

from src.model import EADFlowModule, get_pretrained_vgg

def create_dynamic_sheet_mask(img_rgb, erode_px=50):
    """板金領域を自動検出し、境界エッジ(erode_px=50)を除いたROIマスクを返します。"""
    H, W, _ = img_rgb.shape
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (51, 51), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x_left = stats[largest_label, cv2.CC_STAT_LEFT]
        x_right = x_left + stats[largest_label, cv2.CC_STAT_WIDTH]
    else:
        x_left, x_right = 450, W - 350

    roi_mask = np.zeros((H, W), dtype=np.float32)
    x1 = min(W - 1, max(0, x_left + erode_px))
    x2 = max(x1 + 1, min(W, x_right - erode_px))
    roi_mask[:, x1:x2] = 1.0
    return roi_mask

def calibrate_from_public_good(public_test_dir, npy_dir_s2, npy_dir_s3):
    """
    test_public の正常画像(good_regular)の推論済み .npy から、
    test_private に適用するための正規化スケールと判定閾値を算出します。
    """
    public_images = sorted([
        p for p in glob.glob(os.path.join(public_test_dir, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png") and "ground_truth" not in p.replace("\\", "/")
    ])

    s2_good_vals, s3_good_vals = [], []
    good_items = []

    for img_path in public_images:
        cat = os.path.basename(os.path.dirname(img_path))
        fname = os.path.basename(img_path)
        if ("good" in fname.lower() or "good" in cat.lower()) and "_regular" in fname.lower():
            npy_name = f"{cat}_{fname}".replace(".png", ".npy")
            p_s2 = os.path.join(npy_dir_s2, npy_name)
            p_s3 = os.path.join(npy_dir_s3, npy_name)
            if os.path.exists(p_s2) and os.path.exists(p_s3):
                roi = create_dynamic_sheet_mask(np.array(Image.open(img_path).convert("RGB")), erode_px=50)
                s2 = np.load(p_s2)
                s3 = np.load(p_s3)
                s2_good_vals.append(s2[roi > 0][::8])
                s3_good_vals.append(s3[roi > 0][::8])
                good_items.append((roi, s2, s3))

    if not good_items:
        raise FileNotFoundError("キャリブレーション用の test_public 正常データが見つかりません。パスを確認してください。")

    s2_scale = float(np.percentile(np.concatenate(s2_good_vals), 99.0))
    s3_scale = float(np.percentile(np.concatenate(s3_good_vals), 99.0))

    fused_good_maps = []
    good_pixels = []
    for roi, s2, s3 in good_items:
        n2 = (s2 / max(s2_scale, 1e-6)) * roi
        n3 = (s3 / max(s3_scale, 1e-6)) * roi
        fused = 0.5 * (0.4 * n2 + 0.6 * n3) + 0.5 * (n2 * n3)
        fused = cv2.GaussianBlur(fused, (0, 0), sigmaX=4.0, sigmaY=4.0) * roi
        fused_good_maps.append((roi, fused))
        good_pixels.append(fused[roi > 0][::4])

    good_pixels = np.concatenate(good_pixels)
    vmax = float(np.percentile(good_pixels, 99.95))
    pixel_th = float(np.percentile(good_pixels, 99.85))

    good_energies = []
    for roi, fused in fused_good_maps:
        energy, _, _ = extract_clean_defects(fused, roi, pixel_th, min_area=40)
        good_energies.append(energy)

    image_th = float(max(np.max(good_energies) * 1.15, 1.0))

    print("=== キャリブレーション完了 (test_public 正常基準) ===")
    print(f"・S2 Scale : {s2_scale:.2f} | S3 Scale : {s3_scale:.2f}")
    print(f"・vmax     : {vmax:.3f} | pixel_th : {pixel_th:.3f} | image_th : {image_th:.2f}\n")
    return s2_scale, s3_scale, vmax, pixel_th, image_th

def predict_dual_stage_trimmed(model_s2, model_s3, img_rgb, device, patch_size=256, trim=32, batch_size=16):
    """1枚の画像から Stage 2 と Stage 3 のスコアマップを同時に推論して結合します。"""
    H, W, _ = img_rgb.shape
    img_padded_np = cv2.copyMakeBorder(
        img_rgb, trim, trim, trim, trim, borderType=cv2.BORDER_REFLECT_101
    )
    img_padded = Image.fromarray(img_padded_np)
    Wp, Hp = img_padded.size

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    valid_size = patch_size - trim * 2
    stride = valid_size - 32

    y_coords = list(range(0, Hp - patch_size + 1, stride))
    if y_coords[-1] != Hp - patch_size:
        y_coords.append(Hp - patch_size)

    x_coords = list(range(0, Wp - patch_size + 1, stride))
    if x_coords[-1] != Wp - patch_size:
        x_coords.append(Wp - patch_size)

    coords = [(x, y) for y in y_coords for x in x_coords]

    map_s2 = np.zeros((H, W), dtype=np.float32)
    map_s3 = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i:i + batch_size]
            patches = [
                transform(img_padded.crop((x, y, x + patch_size, y + patch_size)))
                for x, y in batch_coords
            ]
            batch_tensor = torch.stack(patches).to(device)

            # Stage 2 & Stage 3 同時推論
            out_s2 = F.interpolate(
                model_s2(batch_tensor).unsqueeze(1), size=(patch_size, patch_size), mode='bilinear', align_corners=False
            ).squeeze(1).cpu().numpy()

            out_s3 = F.interpolate(
                model_s3(batch_tensor).unsqueeze(1), size=(patch_size, patch_size), mode='bilinear', align_corners=False
            ).squeeze(1).cpu().numpy()

            for (x, y), s2_p, s3_p in zip(batch_coords, out_s2, out_s3):
                map_s2[y:y + valid_size, x:x + valid_size] += s2_p[trim:patch_size - trim, trim:patch_size - trim]
                map_s3[y:y + valid_size, x:x + valid_size] += s3_p[trim:patch_size - trim, trim:patch_size - trim]
                count_map[y:y + valid_size, x:x + valid_size] += 1.0

    denom = np.maximum(count_map, 1.0)
    return map_s2 / denom, map_s3 / denom

def extract_clean_defects(score_map, roi, pixel_th, min_area=40):
    """
    境界張り付きの極細エッジノイズを除外した上で、
    異常エネルギー合計値・クリーン二値化マスク・バウンディングボックス一覧を返します。
    """
    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    roi_xs = np.where(roi.max(axis=0) > 0)[0]
    roi_x_min, roi_x_max = (int(roi_xs[0]), int(roi_xs[-1])) if len(roi_xs) > 0 else (0, score_map.shape[1])

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    clean_mask = np.zeros_like(binary_mask)
    total_energy = 0.0
    boxes = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]

        # ROIの左右端に接していて幅が極端に狭い（35px未満）エッジノイズのみ除外
        touches_border = (x <= roi_x_min + 5) or (x + w >= roi_x_max - 5)
        if touches_border and w < 35:
            continue

        region_mask = (labels == i)
        clean_mask[region_mask] = 255
        excess = np.maximum(score_map[region_mask] - pixel_th, 0.0)
        total_energy += float(np.sum(excess))
        boxes.append((x, y, w, h))

    return total_energy, clean_mask, boxes

def save_visualization(img_rgb, s_map, boxes, save_path, vmin, vmax, pixel_th, image_th, energy):
    is_ng = energy > image_th
    status_text = f"NG (Energy: {energy:.1f} > {image_th:.1f})" if is_ng else f"OK (Energy: {energy:.1f} <= {image_th:.1f})"
    status_color = "red" if is_ng else "green"

    norm_map = np.clip((s_map - vmin) / (vmax - vmin + 1e-8), 0, 1)
    heatmap_color = cv2.cvtColor(cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.65, heatmap_color, 0.35, 0)

    img_boxed = img_rgb.copy()
    for x, y, w, h in boxes:
        pad = 15
        cv2.rectangle(
            img_boxed,
            (max(0, x - pad), max(0, y - pad)),
            (min(img_rgb.shape[1], x + w + pad), min(img_rgb.shape[0], y + h + pad)),
            (255, 0, 0),
            thickness=6
        )

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), gridspec_kw={'height_ratios': [1, 1, 0.5]})
    axes[0].imshow(img_boxed)
    axes[0].set_title(f"test_private Prediction: {status_text} | Regions: {len(boxes)}", color=status_color, fontsize=14, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"Fused Anomaly Heatmap (Range: {vmin:.2f} to {vmax:.2f})", fontsize=12)
    axes[1].axis("off")

    x_profile = s_map.max(axis=0)
    axes[2].plot(x_profile, color="crimson", linewidth=1.2, label="Max Fused Score along Y")
    axes[2].axhline(pixel_th, color="blue", linestyle="--", linewidth=1.0, label=f"Pixel Threshold ({pixel_th:.2f})")
    axes[2].set_xlim(0, s_map.shape[1])
    axes[2].set_ylim(0, max(vmax * 1.2, x_profile.max() * 1.1))
    axes[2].set_xlabel("X Coordinate (px)")
    axes[2].set_ylabel("Fused Score")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def main():
    # --- パス設定 ---
    PUBLIC_TEST_DIR = "./data/mvtec_ad_2/sheet_metal/test_public"
    PRIVATE_TEST_DIR = "./data/mvtec_ad_2/sheet_metal/test_private_mixed"

    CKPT_S2 = "./checkpoints/sheet_metal_stage2_robust/stage2-epoch-epoch=01.ckpt"
    CKPT_S3 = "./checkpoints/sheet_metal_stage3_robust/stage3-epoch-epoch=02.ckpt"

    PUBLIC_NPY_S2 = "D:/results/sheet_metal_best_epoch01"
    PUBLIC_NPY_S3 = "D:/results/sheet_metal_stage3_best"

    OUT_ROOT = "D:/results/sheet_metal_test_private_mixed"
    MASK_DIR = os.path.join(OUT_ROOT, "binary_masks")
    VIS_DIR = os.path.join(OUT_ROOT, "visualizations")
    CSV_PATH = os.path.join(OUT_ROOT, "predictions.csv")

    os.makedirs(MASK_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)

    # 1. test_public の正常データから基準値をキャリブレーション
    s2_scale, s3_scale, vmax, pixel_th, image_th = calibrate_from_public_good(
        PUBLIC_TEST_DIR, PUBLIC_NPY_S2, PUBLIC_NPY_S3
    )

    # 2. Stage 2 と Stage 3 のベストモデルをロード
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_s2 = EADFlowModule.load_from_checkpoint(CKPT_S2, trained_vgg=get_pretrained_vgg(), strict=False).to(device).eval()
    model_s3 = EADFlowModule.load_from_checkpoint(CKPT_S3, trained_vgg=get_pretrained_vgg(), strict=False).to(device).eval()

    # 3. test_private の全画像を検索
    private_images = sorted([
        p for p in glob.glob(os.path.join(PRIVATE_TEST_DIR, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png")
    ])
    if not private_images:
        raise FileNotFoundError(f"test_private に画像が見つかりません: {PRIVATE_TEST_DIR}")

    print(f"test_private 推論対象: {len(private_images)} 枚")

    ng_count = 0
    with open(CSV_PATH, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "relative_path", "prediction", "is_anomaly", "anomaly_energy", "defect_regions"])

        for idx, img_path in enumerate(private_images, 1):
            rel_path = os.path.relpath(img_path, PRIVATE_TEST_DIR)
            safe_name = rel_path.replace("\\", "_").replace("/", "_")

            img_rgb = np.array(Image.open(img_path).convert("RGB"))
            roi = create_dynamic_sheet_mask(img_rgb, erode_px=50)

            # 両ステージ推論＆マルチスケール融合
            s2, s3 = predict_dual_stage_trimmed(model_s2, model_s3, img_rgb, device, patch_size=256, trim=32, batch_size=16)
            n2 = (s2 / max(s2_scale, 1e-6)) * roi
            n3 = (s3 / max(s3_scale, 1e-6)) * roi
            fused = 0.5 * (0.4 * n2 + 0.6 * n3) + 0.5 * (n2 * n3)
            fused = cv2.GaussianBlur(fused, (0, 0), sigmaX=4.0, sigmaY=4.0) * roi

            # 欠陥抽出＆判定
            energy, clean_mask, boxes = extract_clean_defects(fused, roi, pixel_th, min_area=40)
            is_ng = energy > image_th
            pred_label = "NG" if is_ng else "OK"
            if is_ng:
                ng_count += 1

            # 二値化マスク保存 (0 / 255)
            Image.fromarray(clean_mask).save(os.path.join(MASK_DIR, safe_name))

            # 可視化画像保存
            save_visualization(
                img_rgb, fused, boxes,
                os.path.join(VIS_DIR, safe_name),
                0.0, vmax, pixel_th, image_th, energy
            )

            # CSV書き込み
            writer.writerow([os.path.basename(img_path), rel_path, pred_label, int(is_ng), f"{energy:.2f}", len(boxes)])
            print(f"[{idx}/{len(private_images)}] {rel_path} -> {pred_label} (Energy: {energy:.1f} | Regions: {len(boxes)})")

    print(f"\n=== test_private 全推論完了 ===")
    print(f"・総画像数: {len(private_images)} 枚 | NG判定: {ng_count} 枚 | OK判定: {len(private_images) - ng_count} 枚")
    print(f"・判定一覧CSV : {CSV_PATH}")
    print(f"・二値マスク  : {MASK_DIR}")
    print(f"・可視化画像  : {VIS_DIR}")

if __name__ == "__main__":
    main()

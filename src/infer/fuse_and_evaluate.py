import os
import glob
import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, auc

from eval_pixel_metrics import create_dynamic_sheet_mask, find_matching_mask, compute_aupro

def get_region_based_score(score_map, pixel_th, min_area=40):
    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_anomaly_energy = 0.0

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        region_scores = score_map[labels == i]
        excess = np.maximum(region_scores - pixel_th, 0.0)
        total_anomaly_energy += float(np.sum(excess))

    return total_anomaly_energy

def main():
    TEST_DIR = "./data/mvtec_ad_2/sheet_metal/test_public"
    NPY_DIR_S2 = "D:/results/sheet_metal_best_epoch01"
    NPY_DIR_S3 = "D:/results/sheet_metal_stage3_best"
    FUSED_OUT_DIR = "D:/results/sheet_metal_multiscale_fused"
    os.makedirs(FUSED_OUT_DIR, exist_ok=True)

    test_images = sorted([
        p for p in glob.glob(os.path.join(TEST_DIR, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png") and "ground_truth" not in p.replace("\\", "/")
    ])

    # 1. 全画像共通のスケール基準を算出するため、まず正常画像(regular)のベースラインを取得
    s2_good_vals, s3_good_vals = [], []
    raw_items = []

    for img_path in test_images:
        cat = os.path.basename(os.path.dirname(img_path))
        fname = os.path.basename(img_path)
        npy_name = f"{cat}_{fname}".replace(".png", ".npy")

        p_s2 = os.path.join(NPY_DIR_S2, npy_name)
        p_s3 = os.path.join(NPY_DIR_S3, npy_name)
        if not (os.path.exists(p_s2) and os.path.exists(p_s3)):
            continue

        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        roi = create_dynamic_sheet_mask(img_rgb)

        s2 = np.load(p_s2)
        s3 = np.load(p_s3)

        raw_items.append((img_path, cat, fname, npy_name, roi, s2, s3))
        if ("good" in fname.lower() or "good" in cat.lower()) and "_regular" in fname.lower():
            s2_good_vals.append(s2[roi > 0][::8])
            s3_good_vals.append(s3[roi > 0][::8])

    # 正常画像全体の99%点で固定スケーリング（正常画像のノイズを無理やり1.0に増幅しない）
    s2_scale = float(np.percentile(np.concatenate(s2_good_vals), 99.0))
    s3_scale = float(np.percentile(np.concatenate(s3_good_vals), 99.0))

    gt_list, score_list, roi_list = [], [], []
    flat_gts, flat_scores = [], []
    fused_records = []
    good_reg_pixels = []

    # 2. 固定スケールで Stage 2 と Stage 3 を融合
    for img_path, cat, fname, npy_name, roi, s2, s3 in raw_items:
        n2 = (s2 / max(s2_scale, 1e-6)) * roi
        n3 = (s3 / max(s3_scale, 1e-6)) * roi

        # 加算(0.5) + 乗算(0.5) のハイブリッド融合（AU-PROとImage AUROCを両立）
        fused = 0.5 * (0.4 * n2 + 0.6 * n3) + 0.5 * (n2 * n3)
        fused = cv2.GaussianBlur(fused, (0, 0), sigmaX=4.0, sigmaY=4.0) * roi

        np.save(os.path.join(FUSED_OUT_DIR, npy_name), fused)
        fused_records.append((fname, cat, roi, fused))

        if ("good" in fname.lower() or "good" in cat.lower()) and "_regular" in fname.lower():
            good_reg_pixels.append(fused[roi > 0][::4])

        mask_path = find_matching_mask(img_path, TEST_DIR)
        if mask_path and os.path.exists(mask_path):
            gt = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
        else:
            gt = np.zeros_like(roi, dtype=np.uint8)

        s_sub = fused[::2, ::2]
        gt_sub = gt[::2, ::2]
        roi_sub = roi[::2, ::2]

        gt_list.append(gt_sub)
        score_list.append(s_sub)
        roi_list.append(roi_sub)

        valid_idx = (roi_sub > 0)
        flat_gts.append(gt_sub[valid_idx])
        flat_scores.append(s_sub[valid_idx])

    # 3. 領域エネルギー法で Image-level AUROC を算出
    pixel_th = float(np.percentile(np.concatenate(good_reg_pixels), 99.85))
    img_y_true_all, img_y_scores_all = [], []
    img_y_true_reg, img_y_scores_reg = [], []

    for fname, cat, roi, fused in fused_records:
        is_anom = 1 if ("bad" in fname.lower() or "bad" in cat.lower()) else 0
        score = get_region_based_score(fused, pixel_th)
        img_y_true_all.append(is_anom)
        img_y_scores_all.append(score)
        if "_regular" in fname.lower():
            img_y_true_reg.append(is_anom)
            img_y_scores_reg.append(score)

    print("=== [修正版マルチスケール融合 (Stage 2 + Stage 3) 結果] ===")
    print(f"・Image AUROC (全条件)   : {roc_auc_score(img_y_true_all, img_y_scores_all):.4f}")
    print(f"・Image AUROC (regular)  : {roc_auc_score(img_y_true_reg, img_y_scores_reg):.4f}")
    print(f"・Pixel-level AUROC      : {roc_auc_score(np.concatenate(flat_gts), np.concatenate(flat_scores)):.4f}")
    print(f"・AU-PRO (FPR <= 0.30)   : {compute_aupro(gt_list, score_list, roi_list, max_fpr=0.30):.4f}")
    print(f"・AU-PRO (FPR <= 0.05)   : {compute_aupro(gt_list, score_list, roi_list, max_fpr=0.05):.4f}")

if __name__ == "__main__":
    main()

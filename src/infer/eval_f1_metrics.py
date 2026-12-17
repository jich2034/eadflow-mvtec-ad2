import os
import glob
import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score

def create_dynamic_sheet_mask(img_rgb, erode_px=50):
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

    roi_mask = np.zeros((H, W), dtype=np.uint8)
    x1 = min(W - 1, max(0, x_left + erode_px))
    x2 = max(x1 + 1, min(W, x_right - erode_px))
    roi_mask[:, x1:x2] = 1
    return roi_mask

def find_matching_mask(img_path, test_dir):
    fname = os.path.basename(img_path)
    stem = fname.replace(".png", "")

    p1 = img_path.replace(".png", "_mask.png")
    if os.path.exists(p1):
        return p1

    rel_path = os.path.relpath(img_path, test_dir)
    for cand in [
        os.path.join(test_dir, "ground_truth", rel_path.replace(".png", "_mask.png")),
        os.path.join(test_dir, "ground_truth", rel_path)
    ]:
        if os.path.exists(cand):
            return cand

    matches = glob.glob(os.path.join(test_dir, "**", f"{stem}_mask.png"), recursive=True)
    return matches[0] if matches else None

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

def compute_f1_max(y_true, y_scores):
    """PR曲線から理論上の最大F1スコア (F1-max) とその時の適合率・再現率を算出します。"""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    best_th = float(thresholds[best_idx]) if best_idx < len(thresholds) else float(thresholds[-1])
    return float(f1_scores[best_idx]), float(precisions[best_idx]), float(recalls[best_idx]), best_th

def main():
    TEST_DIR = "./data/mvtec_ad_2/sheet_metal/test_public"
    FUSED_NPY_DIR = "D:/results/sheet_metal_multiscale_fused"

    test_images = sorted([
        p for p in glob.glob(os.path.join(TEST_DIR, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png") and "ground_truth" not in p.replace("\\", "/")
    ])
    if not test_images:
        raise FileNotFoundError(f"テスト画像が見つかりません: {TEST_DIR}")

    # 1. 正常画像(good_regular)から運用閾値(pixel_th, image_th)を再現
    good_pixels = []
    good_maps = []
    all_records = []

    for img_path in test_images:
        cat = os.path.basename(os.path.dirname(img_path))
        fname = os.path.basename(img_path)
        npy_path = os.path.join(FUSED_NPY_DIR, f"{cat}_{fname}".replace(".png", ".npy"))
        if not os.path.exists(npy_path):
            continue

        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        roi = create_dynamic_sheet_mask(img_rgb, erode_px=50)
        s_map = np.load(npy_path) * roi

        full_lower = (img_path + "_" + npy_path).lower()
        is_anom = 1 if "bad" in full_lower else 0
        is_reg = "_regular" in fname.lower()

        if is_anom == 0 and is_reg:
            good_pixels.append(s_map[roi > 0][::4])
            good_maps.append(s_map)

        mask_path = find_matching_mask(img_path, TEST_DIR)
        all_records.append((img_path, mask_path, roi, s_map, is_anom, is_reg))

    pixel_th = float(np.percentile(np.concatenate(good_pixels), 99.85))
    good_energies = [get_region_based_score(m, pixel_th) for m in good_maps]
    image_th = float(max(np.max(good_energies) * 1.15, 1.0))

    # 2. Image-level 評価 & Pixel-level 配列収集 (2x2間引きで高速計算)
    y_true_all, y_score_all = [], []
    y_true_reg, y_score_reg = [], []
    px_gts_all, px_scores_all = [], []
    px_gts_reg, px_scores_reg = [], []

    for img_path, mask_path, roi, s_map, is_anom, is_reg in all_records:
        energy = get_region_based_score(s_map, pixel_th)
        y_true_all.append(is_anom)
        y_score_all.append(energy)
        if is_reg:
            y_true_reg.append(is_anom)
            y_score_reg.append(energy)

        if mask_path and os.path.exists(mask_path):
            gt = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
        else:
            gt = np.zeros_like(roi, dtype=np.uint8)

        s_sub = s_map[::2, ::2]
        gt_sub = gt[::2, ::2]
        roi_sub = roi[::2, ::2]
        valid = (roi_sub > 0)

        px_gts_all.append(gt_sub[valid])
        px_scores_all.append(s_sub[valid])
        if is_reg:
            px_gts_reg.append(gt_sub[valid])
            px_scores_reg.append(s_sub[valid])

    y_true_all = np.array(y_true_all)
    y_score_all = np.array(y_score_all)
    y_true_reg = np.array(y_true_reg)
    y_score_reg = np.array(y_score_reg)

    # 運用閾値 (image_th) 適用時の F1 / Precision / Recall
    pred_all = (y_score_all > image_th).astype(int)
    pred_reg = (y_score_reg > image_th).astype(int)

    print("==========================================================")
    print("  1. Image-level 評価（運用閾値 image_th 適用時）")
    print("==========================================================")
    print(f"[全条件 114枚] F1: {f1_score(y_true_all, pred_all):.4f} | Precision: {precision_score(y_true_all, pred_all):.4f} | Recall: {recall_score(y_true_all, pred_all):.4f}")
    print(f"[標準 regular] F1: {f1_score(y_true_reg, pred_reg):.4f} | Precision: {precision_score(y_true_reg, pred_reg):.4f} | Recall: {recall_score(y_true_reg, pred_reg):.4f}\n")

    print("==========================================================")
    print("  2. Image-level F1-max（最適閾値における最大F1）")
    print("==========================================================")
    f1_m_all, p_m_all, r_m_all, th_m_all = compute_f1_max(y_true_all, y_score_all)
    f1_m_reg, p_m_reg, r_m_reg, th_m_reg = compute_f1_max(y_true_reg, y_score_reg)
    print(f"[全条件 114枚] F1-max: {f1_m_all:.4f} (P={p_m_all:.4f}, R={r_m_all:.4f}, th={th_m_all:.1f})")
    print(f"[標準 regular] F1-max: {f1_m_reg:.4f} (P={p_m_reg:.4f}, R={r_m_reg:.4f}, th={th_m_reg:.1f})\n")

    print("==========================================================")
    print("  3. Pixel-level F1-max（領域一致度の最大F1）")
    print("==========================================================")
    px_f1_all, px_p_all, px_r_all, _ = compute_f1_max(np.concatenate(px_gts_all), np.concatenate(px_scores_all))
    px_f1_reg, px_p_reg, px_r_reg, _ = compute_f1_max(np.concatenate(px_gts_reg), np.concatenate(px_scores_reg))
    print(f"[全条件 114枚] Pixel F1-max: {px_f1_all:.4f} (P={px_p_all:.4f}, R={px_r_all:.4f})")
    print(f"[標準 regular] Pixel F1-max: {px_f1_reg:.4f} (P={px_p_reg:.4f}, R={px_r_reg:.4f})")

if __name__ == "__main__":
    main()

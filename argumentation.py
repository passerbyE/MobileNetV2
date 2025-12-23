import glob
import os
import random

import cv2
import numpy as np

# 參數設定
HSV_H = 0.015  # 調整幅度 (fraction)
HSV_S = 0.4
HSV_V = 0.3
ERASING_PROB = 0  # 隨機遮擋機率
TRANSLATE_MAX_SHIFT = 20  # 平移最大位移
SCALE_RANGE = (0.8, 1.2)  # 縮放比例範圍
PERSPECTIVE_SHIFT = 0.1  # 透視變換最大偏移
CROP_FRACTION = 0.1  # 隨機裁切比例


def adjust_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    hue_delta = random.uniform(-HSV_H, HSV_H) * 180
    h = (h + hue_delta) % 180
    s_factor = 1 + random.uniform(-HSV_S, HSV_S)
    v_factor = 1 + random.uniform(-HSV_V, HSV_V)
    s = np.clip(s * s_factor, 0, 255)
    v = np.clip(v * v_factor, 0, 255)
    hsv = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def random_erasing(img):
    h, w, _ = img.shape
    erase_area = random.uniform(0.02, 0.2) * h * w
    aspect_ratio = random.uniform(0.3, 3.3)
    h_erase = int(round(np.sqrt(erase_area * aspect_ratio)))
    w_erase = int(round(np.sqrt(erase_area / aspect_ratio)))
    if h_erase < h and w_erase < w:
        x = random.randint(0, w - w_erase)
        y = random.randint(0, h - h_erase)
        img[y : y + h_erase, x : x + w_erase] = np.random.randint(
            0, 256, (h_erase, w_erase, 3), dtype=np.uint8
        )
    return img


def random_translate(img, max_shift=20):
    h, w = img.shape[:2]
    tx = random.randint(-max_shift, max_shift)
    ty = random.randint(-max_shift, max_shift)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h))


def random_scale(img, scale_range=(0.8, 1.2)):
    h, w = img.shape[:2]
    scale = random.uniform(*scale_range)
    new_w, new_h = int(w * scale), int(h * scale)
    scaled_img = cv2.resize(img, (new_w, new_h))
    return cv2.resize(scaled_img, (w, h))


def random_perspective(img, max_shift=0.1):
    h, w = img.shape[:2]
    shift_limit = int(min(w, h) * max_shift)
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32(
        [
            [
                random.randint(-shift_limit, shift_limit),
                random.randint(-shift_limit, shift_limit),
            ],
            [
                w + random.randint(-shift_limit, shift_limit),
                random.randint(-shift_limit, shift_limit),
            ],
            [
                w + random.randint(-shift_limit, shift_limit),
                h + random.randint(-shift_limit, shift_limit),
            ],
            [
                random.randint(-shift_limit, shift_limit),
                h + random.randint(-shift_limit, shift_limit),
            ],
        ]
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img, M, (w, h))


def random_crop_fraction(img, fraction=0.1):
    h, w = img.shape[:2]
    crop_h = int(h * fraction)
    crop_w = int(w * fraction)
    y1 = random.randint(0, crop_h)
    x1 = random.randint(0, crop_w)
    y2 = h - random.randint(0, crop_h)
    x2 = w - random.randint(0, crop_w)
    cropped = img[y1:y2, x1:x2]
    return cv2.resize(cropped, (w, h))


def process_folder(folder_path):
    # 不另外建立 'augmented' 資料夾，直接寫回原資料夾
    img_paths = glob.glob(os.path.join(folder_path, "*.jpg")) + glob.glob(
        os.path.join(folder_path, "*.png")
    )
    for img_path in img_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue
        aug_img = adjust_hsv(img.copy())
        if random.random() < ERASING_PROB:
            aug_img = random_erasing(aug_img)
        # 使用參數
        aug_img = random_translate(aug_img, max_shift=TRANSLATE_MAX_SHIFT)
        aug_img = random_scale(aug_img, scale_range=SCALE_RANGE)
        aug_img = random_perspective(aug_img, max_shift=PERSPECTIVE_SHIFT)
        aug_img = random_crop_fraction(aug_img, fraction=CROP_FRACTION)
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)
        out_path = os.path.join(folder_path, f"{name}_aug{ext}")
        cv2.imwrite(out_path, aug_img)
        print(f"儲存: {out_path}")


def main(root_folder):
    for sub_folder in os.listdir(root_folder):
        sub_folder_path = os.path.join(root_folder, sub_folder)
        if os.path.isdir(sub_folder_path):
            print(f"處理資料夾: {sub_folder_path}")
            process_folder(sub_folder_path)


if __name__ == "__main__":
    root_dir = r"C:\Users\info115\Desktop\Fruit\train"
    if not os.path.isdir(root_dir):
        print("指定根目錄不是有效的資料夾")
    else:
        main(root_dir)

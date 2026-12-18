"""Kiểm chứng: hàm tự cài đặt cho kết quả giống hệt OpenCV trên 500 ảnh kho.

Chỉ dùng để kiểm tra, hệ thống chạy không cần OpenCV. Cài tạm bằng
    pip install opencv-python
rồi chạy từ thư mục gốc dự án:
    python tools/so_sanh_tu_cai_dat.py
"""
import csv
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import tu_cai_dat as tcd  # noqa: E402

loi = 0
rows = list(csv.DictReader((ROOT / 'data/manifest.csv').read_text(encoding='utf-8-sig').splitlines()))
for row in rows:
    rgb = np.array(Image.open(ROOT / 'data' / row['image_path']).convert('RGB'))
    mask = np.array(Image.open(ROOT / 'data' / row['mask_path']))
    hsv_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if not np.array_equal(hsv_cv, tcd.rgb_sang_hsv(rgb)):
        loi += 1; print('HSV khác:', row['image_id'])
    hist_cv = cv2.calcHist([hsv_cv], [0, 1, 2], mask, [8, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
    if not np.array_equal(hist_cv.astype(np.int64), tcd.histogram_hsv(hsv_cv, mask)):
        loi += 1; print('Histogram khác:', row['image_id'])
    if cv2.boundingRect(mask) != tcd.hop_bao(mask):
        loi += 1; print('Hộp bao khác:', row['image_id'])
    mo = cv2.moments((mask > 0).astype(np.uint8), binaryImage=True)
    m00, hu = tcd.moment_hu(mask)
    if m00 != mo['m00'] or not np.array_equal(cv2.HuMoments(mo).flatten(), hu):
        loi += 1; print('Moment Hu khác:', row['image_id'])
print(f'Đã so {len(rows)} ảnh, số chỗ khác: {loi}')

# Các hàm nhóm tự viết, không dùng OpenCV
from collections import deque
import numpy as np

# 1. Đổi RGB sang HSV
# V = max, S = 255*(max-min)/max, H tính theo kênh lớn nhất rồi chia 2 (0..179)
# Chia số nguyên bằng bảng tính sẵn, làm tròn giống OpenCV
_DICH = 12
_NUA = 1 << (_DICH - 1)


def _bang_nghich_dao(tu_so):
    bang = np.zeros(256, dtype=np.int64)
    i = np.arange(1, 256, dtype=np.float64)
    bang[1:] = np.rint((tu_so << _DICH) / i).astype(np.int64)
    return bang


_BANG_S = _bang_nghich_dao(255)
_BANG_H = np.zeros(256, dtype=np.int64)
_BANG_H[1:] = np.rint((180 << _DICH) / (6.0 * np.arange(1, 256))).astype(np.int64)


def rgb_sang_hsv(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Cần ảnh RGB uint8')
    r = rgb[:, :, 0].astype(np.int64)
    g = rgb[:, :, 1].astype(np.int64)
    b = rgb[:, :, 2].astype(np.int64)
    v = np.maximum(np.maximum(r, g), b)
    nho_nhat = np.minimum(np.minimum(r, g), b)
    diff = v - nho_nhat

    s = (diff * _BANG_S[v] + _NUA) >> _DICH

    # H: max là R, G hay B thì dùng công thức khác nhau
    h = np.where(v == r, g - b,
                 np.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * _BANG_H[diff] + _NUA) >> _DICH
    h = np.where(h < 0, h + 180, h)

    return np.stack([h, s, v], axis=-1).astype(np.uint8)


# 2. Histogram HSV 8x4x4 = 128 ô
def chi_so_o_mau(hsv, so_o_h=8, so_o_s=4, so_o_v=4):
    # ô thứ j = (bH*4 + bS)*4 + bV
    h = hsv[..., 0].astype(np.int64)
    s = hsv[..., 1].astype(np.int64)
    v = hsv[..., 2].astype(np.int64)
    b_h = np.minimum(h * so_o_h // 180, so_o_h - 1)
    b_s = s * so_o_s // 256
    b_v = v * so_o_v // 256
    return (b_h * so_o_s + b_s) * so_o_v + b_v


def histogram_hsv(hsv, mask):
    # chỉ đếm pixel trong mask
    chi_so = chi_so_o_mau(hsv)[mask != 0]
    dem = np.zeros(128, dtype=np.int64)
    for j in chi_so:
        dem[j] += 1
    return dem


# 3. Hộp bao của chai: x, y, rộng, cao
def hop_bao(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


# 4. Moment và 7 moment Hu
def moment_khong_gian(mask):
    # m_pq = tổng x^p * y^q của các pixel chai
    ys, xs = np.nonzero(mask)
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    m = {}
    for p in range(4):
        for q in range(4 - p):
            m[(p, q)] = float(np.sum(x ** p * y ** q))
    return m


def moment_hu(mask):
    # m_pq -> trọng tâm -> moment trung tâm -> chuẩn hóa -> 7 số Hu
    m = moment_khong_gian(mask)
    m00 = m[(0, 0)]
    if m00 == 0:
        raise ValueError('Mask rỗng')
    nghich = 1.0 / m00
    xb = m[(1, 0)] * nghich
    yb = m[(0, 1)] * nghich

    # moment trung tâm (trừ trọng tâm nên không phụ thuộc vị trí)
    mu20 = m[(2, 0)] - m[(1, 0)] * xb
    mu11 = m[(1, 1)] - m[(1, 0)] * yb
    mu02 = m[(0, 2)] - m[(0, 1)] * yb
    mu30 = m[(3, 0)] - xb * (3 * mu20 + xb * m[(1, 0)])
    mu21 = m[(2, 1)] - xb * (2 * mu11 + xb * m[(0, 1)]) - yb * mu20
    mu12 = m[(1, 2)] - yb * (2 * mu11 + yb * m[(1, 0)]) - xb * mu02
    mu03 = m[(0, 3)] - yb * (3 * mu02 + yb * m[(0, 1)])

    # chia theo diện tích để không phụ thuộc kích thước
    s2 = nghich * nghich
    s3 = s2 * np.sqrt(nghich)
    n20, n11, n02 = mu20 * s2, mu11 * s2, mu02 * s2
    n30, n21, n12, n03 = mu30 * s3, mu21 * s3, mu12 * s3, mu03 * s3

    # 7 công thức Hu, a b c d là các phần dùng chung
    a = n30 + n12
    b = n21 + n03
    c = n30 - 3 * n12
    d = 3 * n21 - n03
    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4 * n11 * n11
    h3 = c * c + d * d
    h4 = a * a + b * b
    e = a * (a * a - 3 * (b * b))
    f = b * (3 * (a * a) - b * b)
    h5 = c * e + d * f
    h6 = (n20 - n02) * (a * a - b * b) + 4 * n11 * a * b
    h7 = d * e - c * f
    return m00, np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float64)


# 5. Loang và gán nhãn vùng liên thông (4 hướng)
_HANG_XOM_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def loang(anh_nhi_phan, y0, x0):
    # BFS từ (y0, x0) qua các pixel cùng giá trị
    cao, rong = anh_nhi_phan.shape
    gia_tri = anh_nhi_phan[y0, x0]
    da_tham = np.zeros((cao, rong), dtype=bool)
    da_tham[y0, x0] = True
    hang_doi = deque([(y0, x0)])
    while hang_doi:
        y, x = hang_doi.popleft()
        for dy, dx in _HANG_XOM_4:
            ny, nx = y + dy, x + dx
            if 0 <= ny < cao and 0 <= nx < rong and not da_tham[ny, nx] \
                    and anh_nhi_phan[ny, nx] == gia_tri:
                da_tham[ny, nx] = True
                hang_doi.append((ny, nx))
    return da_tham


def gan_nhan_lien_thong(anh_nhi_phan):
    nhan = np.zeros(anh_nhi_phan.shape, dtype=np.int64)
    so_nhan = 0
    for y, x in zip(*np.nonzero(anh_nhi_phan)):
        if nhan[y, x] == 0:
            so_nhan += 1
            nhan[loang(anh_nhi_phan != 0, y, x)] = so_nhan
    return nhan


# 6. Khoảng cách L1, L2 và trung vị
def khoang_cach_l1(a, b):
    return np.sum(np.abs(np.asarray(a) - np.asarray(b)), axis=-1)


def khoang_cach_l2(a, b):
    hieu = np.asarray(a) - np.asarray(b)
    return np.sqrt(np.sum(hieu * hieu, axis=-1))


def trung_vi(gia_tri):
    day = sorted(gia_tri)
    n = len(day)
    if n == 0:
        raise ValueError('Danh sách rỗng')
    giua = n // 2
    return day[giua] if n % 2 == 1 else (day[giua - 1] + day[giua]) / 2.0

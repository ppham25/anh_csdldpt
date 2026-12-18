"""Trích 6 bộ đặc trưng và chuẩn hóa (phương án C70).

Bộ đặc trưng (đúng như báo cáo):
  HSV128 (global_color)  histogram HSV toàn vùng chai      L1, trọng số 0,10
  HSV384 (regions)       histogram HSV theo 3 dải           L1, trọng số 0,10
  Shape9 (shape)         rộng/cao, extent, 7 Hu-log         L2, trọng số 0,25
  GLCM4  (glcm)          contrast, homogeneity, energy, corr L2, trọng số 0,05
  PWH192 (joint)         histogram RGB có trọng số, 3 dải   L1, trọng số 0,20
  C10    (body_conditional) màu thân chai                   L1, trọng số 0,30
Tổng 727 số. Mọi phép tính cơ bản (HSV, histogram, moment, khoảng cách)
nằm trong tu_cai_dat.py, không dùng OpenCV.
"""
import numpy as np
from image_processing import validate
import tu_cai_dat as tcd
ATOL = 1e-06
KEYS = ('global_color', 'regions', 'shape', 'glcm', 'joint', 'body_conditional')
DIMENSIONS = (128, 384, 9, 4, 192, 10)
WEIGHTS = (0.1, 0.1, 0.25, 0.05, 0.2, 0.3)
CONFIG = {'channels': [0, 1, 2], 'hist_size': [8, 4, 4], 'ranges': [0, 180, 0, 256, 0, 256]}

def region_histogram(hsv, region_mask, region_name, start, end):
    """[HSV128 / HSV384] Histogram HSV 8 x 4 x 4 = 128 ô của một vùng (bài 11, slide 8).
    Vào: ảnh HSV (400x300x3), mask vùng. Ra: dict có 'vector' 128 số, tổng = 1.
    c_j = số pixel thuộc ô j, p_j = c_j / N (N = số pixel chai trong vùng).
    """
    n_pixels = int(np.count_nonzero(region_mask))
    if n_pixels == 0:
        raise ValueError(f'Vùng {region_name} [{start}, {end}) không có pixel vật thể')
    # Tự đếm histogram 8 x 4 x 4 ô màu (tu_cai_dat.histogram_hsv)
    counts = tcd.histogram_hsv(hsv, region_mask).astype(np.float64).reshape(8, 4, 4)
    if counts.shape != (8, 4, 4):
        raise ValueError(f'Histogram vùng {region_name} sai kích thước: {counts.shape}')
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError(f'Histogram vùng {region_name} có số không hữu hạn hoặc âm')
    if not np.equal(counts, np.floor(counts)).all():
        raise ValueError(f'Counts vùng {region_name} có giá trị không nguyên')
    counts_sum = float(counts.sum(dtype=np.float64))
    if counts_sum != n_pixels:
        raise ValueError(f'Vùng {region_name}: tổng counts={counts_sum} khác N={n_pixels}')
    raw_counts = counts.reshape(-1, order='C').astype(np.int64)
    vector = raw_counts.astype(np.float64) / n_pixels
    if vector.shape != (128,) or not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError(f'Vector vùng {region_name} phải có 128 số hữu hạn, không âm')
    vector_sum = float(vector.sum())
    if not np.isclose(vector_sum, 1.0, atol=ATOL, rtol=0.0):
        raise ValueError(f'Vùng {region_name}: tổng vector={vector_sum} không gần 1')
    return {'name': region_name, 'y_start_inclusive': start, 'y_end_exclusive': end, 'N': n_pixels,
        'counts_sum': counts_sum, 'raw_counts': raw_counts.tolist(), 'vector': vector.tolist(),
        'vector_length': 128, 'vector_sum': vector_sum}
GLCM_CONFIG = {'gray_levels': 16, 'offsets': [[1, 0], [1, 1], [0, 1], [-1, 1]], 'symmetric': True,
    'aggregation': 'mean', 'dimensions': 4, 'field_order': ['contrast', 'homogeneity', 'energy',
    'correlation'], 'gray_formula': '0.299*R + 0.587*G + 0.114*B', 'quantization': 'min(15, floor(gray / 16))',
    'pair_policy': 'both pixels inside mask; no wrap; reject direction without pairs'}

def glcm_direction(quantized, foreground, dx, dy):
    """[GLCM4] Ma trận đồng xuất hiện 16x16 cho một độ lệch (dx, dy).
    Chỉ đếm cặp mà cả hai pixel thuộc mask; đối xứng hóa P = (C + C^T) / (2n).
    """
    height, width = quantized.shape
    if abs(dx) >= width or abs(dy) >= height:
        raise ValueError(f'GLCM offset ({dx}, {dy}) has no valid masked pixel pairs')
    source_y = slice(max(0, -dy), min(height, height - dy))
    source_x = slice(max(0, -dx), min(width, width - dx))
    target_y = slice(max(0, dy), min(height, height + dy))
    target_x = slice(max(0, dx), min(width, width + dx))
    valid = foreground[source_y, source_x] & foreground[target_y, target_x]
    pair_count = int(np.count_nonzero(valid))
    if not pair_count:
        raise ValueError(f'GLCM offset ({dx}, {dy}) has no valid masked pixel pairs')
    first = quantized[source_y, source_x][valid]
    second = quantized[target_y, target_x][valid]
    counts = np.bincount(first * 16 + second, minlength=256).reshape(16, 16)
    symmetric = counts + counts.T
    return (symmetric.astype(np.float64) / float(2 * pair_count), pair_count)

def compute_glcm(rgb, mask):
    """[GLCM4] Đặc trưng kết cấu: xám 16 mức, 4 hướng (1,0) (1,1) (0,1) (-1,1).
    Mỗi hướng tính contrast, homogeneity, energy, correlation rồi lấy trung bình.
    Ra: vector 4 số [contrast, homogeneity, energy, correlation].
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or (mask.dtype != np.uint8) or (mask.shape != rgb.shape[:2]) or (not np.isin(mask,
        [0, 255]).all()):
        raise ValueError('GLCM requires RGB uint8 and matching binary 0/255 mask')
    foreground = mask != 0
    if not foreground.any():
        raise ValueError('GLCM mask is empty')
    channels = rgb.astype(np.int64)
    gray_thousand = 299 * channels[:, :, 0] + 587 * channels[:, :, 1] + 114 * channels[:, :, 2]
    quantized = np.minimum(15, gray_thousand // 16000)
    indices = np.arange(16, dtype=np.float64)
    delta_sq = (indices[:, None] - indices[None, :]) ** 2
    directional = []
    pair_counts = []
    for dx, dy in GLCM_CONFIG['offsets']:
        p, count = glcm_direction(quantized, foreground, dx, dy)
        marginal_x, marginal_y = (p.sum(axis=1), p.sum(axis=0))
        mu_x, mu_y = (np.dot(indices, marginal_x), np.dot(indices, marginal_y))
        sigma_x = np.sqrt(np.dot((indices - mu_x) ** 2, marginal_x))
        sigma_y = np.sqrt(np.dot((indices - mu_y) ** 2, marginal_y))
        correlation = 1.0 if sigma_x == 0 or sigma_y == 0 else np.sum((indices[:, None] - mu_x) * (indices[None,
            :] - mu_y) * p) / (sigma_x * sigma_y)
        directional.append([np.sum(delta_sq * p), np.sum(p / (1.0 + delta_sq)), np.sqrt(np.sum(p * p)),
            correlation])
        pair_counts.append(count)
    vector = np.mean(np.asarray(directional, dtype=np.float64), axis=0)
    if vector.shape != (4,) or not np.isfinite(vector).all():
        raise ValueError('Invalid 4-dimensional GLCM vector')
    return {'vector': vector.tolist(), 'vector_length': 4, 'pair_counts': pair_counts, 'config': GLCM_CONFIG}

def compute_color_shape_features(rgb, mask):
    """[HSV128, HSV384, Shape9] Tính 3 bộ đặc trưng từ ảnh và mask.
    - HSV128: histogram toàn vùng chai.
    - HSV384: chia hộp bao thành 3 dải trên/giữa/dưới, mỗi dải 128 ô (ý chia vùng, slide 15).
    - Shape9: [rộng/cao, extent = N/(w*h), 7 moment Hu sau log có dấu] (slide 19, 25).
    """
    height, width = mask.shape
    n = int(np.count_nonzero(mask))
    ys, xs = np.nonzero(mask)
    x_min, x_max, y_min, y_max = map(int, (xs.min(), xs.max(), ys.min(), ys.max()))
    w, h = (x_max - x_min + 1, y_max - y_min + 1)
    if h < 3:
        raise ValueError('Mask bbox height is less than three pixels')
    hsv = tcd.rgb_sang_hsv(rgb)
    global_hist = region_histogram(hsv, mask, 'global', 0, height)
    edges = [y_min, y_min + h // 3, y_min + 2 * h // 3, y_min + h]
    regions = []
    for i, name in enumerate(('top', 'middle', 'bottom')):
        region_mask = np.zeros_like(mask)
        region_mask[edges[i]:edges[i + 1], :] = mask[edges[i]:edges[i + 1], :]
        regions.append(region_histogram(hsv, region_mask, name, edges[i], edges[i + 1]))
    if sum((region['N'] for region in regions)) != n:
        raise ValueError('Region foreground counts do not sum to N')
    color_vector = np.concatenate([region['vector'] for region in regions])
    if color_vector.shape != (384,) or not np.isfinite(color_vector).all() or np.any(color_vector < 0) or (not np.isclose(color_vector.sum(),
        3, atol=1e-06, rtol=0)):
        raise ValueError('Invalid 384-dimensional region histogram')
    m00, hu_raw = tcd.moment_hu(mask)
    if m00 != n:
        raise ValueError('Moment m00 differs from N')
    if hu_raw.shape != (7,) or not np.isfinite(hu_raw).all():
        raise ValueError('Invalid raw Hu moments')
    hu_log = np.zeros(7, dtype=np.float64)
    nonzero = hu_raw != 0
    hu_log[nonzero] = -np.sign(hu_raw[nonzero]) * np.log10(np.maximum(np.abs(hu_raw[nonzero]), 1e-30))
    shape = np.concatenate(([w / h, n / (w * h)], hu_log))
    if shape.shape != (9,) or not np.isfinite(shape).all():
        raise ValueError('Invalid 9-dimensional shape vector')
    return {'width': width, 'height': height, 'N': n, 'bbox': {'x_min': x_min, 'y_min': y_min,
        'x_max': x_max, 'y_max': y_max, 'w': w, 'h': h}, 'hsv_global': global_hist, 'hsv_regions': {'region_edges': edges,
        'regions': regions, 'vector': color_vector.tolist(), 'vector_length': 384, 'vector_sum': float(color_vector.sum())},
        'shape': {'aspect_ratio': w / h, 'extent': n / (w * h), 'm00': m00, 'hu_raw': hu_raw.tolist(),
        'hu_log': hu_log.tolist(), 'vector': shape.tolist(), 'vector_length': 9}}
JOINT_CONFIG = {'bins_per_channel': 4, 'epsilon': 0.00392156862745098}

def pwh_joint_rgb(rgb, mask, chunk_size=1024):
    """[PWH192] Histogram có trọng số theo slide 14 bài 11.
    64 màu đại diện = lưới 4x4x4 tâm RGB. Mỗi pixel bỏ phiếu cho cả 64 màu với
    trọng số tỉ lệ nghịch khoảng cách u_i = 1 / (||p - c_i|| / sqrt(3) + 1/255),
    chuẩn hóa tổng phiếu = 1. Làm cho 3 dải -> 3 x 64 = 192 số.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or (mask.shape != rgb.shape[:2]) or (not np.isin(mask,
        [0, 255]).all()):
        raise ValueError('Joint PWH requires RGB uint8 and aligned binary mask')
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('Positive integer chunk size required')
    ys = np.nonzero(mask)[0]
    if not len(ys):
        raise ValueError('Empty joint PWH mask')
    y0, height = (int(ys.min()), int(ys.max() - ys.min() + 1))
    edges = [y0, y0 + height // 3, y0 + 2 * height // 3, y0 + height]
    axis = (np.arange(JOINT_CONFIG['bins_per_channel']) + 0.5) / JOINT_CONFIG['bins_per_channel']
    centers = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    blocks = []
    for a, b in zip(edges, edges[1:]):
        pixels = rgb[a:b][mask[a:b] != 0].astype(np.float64) / 255
        if not len(pixels):
            raise ValueError('Empty joint PWH region')
        hist = np.zeros(len(centers), dtype=np.float64)
        for start in range(0, len(pixels), chunk_size):
            delta = pixels[start:start + chunk_size, None, :] - centers
            distance = np.sqrt(np.sum(delta * delta, axis=2)) / np.sqrt(3.0)
            votes = 1 / (distance + JOINT_CONFIG['epsilon'])
            votes /= votes.sum(axis=1, keepdims=True)
            hist += votes.sum(axis=0)
        blocks.append(hist / len(pixels))
    vector = np.concatenate(blocks)
    if vector.shape != (192,) or not np.isfinite(vector).all() or (not np.allclose(vector.reshape(3,
        64).sum(1), 1, atol=1e-12)):
        raise ValueError('Invalid joint PWH vector')
    return vector
BODY_CONFIG = {'conditional_hue_bins': 6, 'neutral_value_bins': 4, 'conditional_confidence_tau': 0.05}

def conditional_profile(pixels):
    """[C10] Màu thân chai: 6 ô Hue (pixel có màu) + 4 ô độ sáng V (pixel ít màu).
    Phiếu có màu của pixel a = S/255 * V/255 chia vào hai ô Hue kề nhau (Hue là vòng tròn).
    Ra: vector 10 số, tổng = 1.
    """
    if pixels.dtype != np.uint8 or pixels.ndim != 2 or pixels.shape[1] != 3 or (not len(pixels)) or np.any(pixels[:,
        0] >= 180):
        raise ValueError('Expected nonempty uint8 OpenCV HSV pixel rows')
    bins = BODY_CONFIG['conditional_hue_bins']
    nb = BODY_CONFIG['neutral_value_bins']
    chroma = pixels[:, 1].astype(float) / 255 * pixels[:, 2].astype(float) / 255
    position = pixels[:, 0].astype(float) * bins / 180
    lo = np.floor(position).astype(int) % bins
    frac = position - np.floor(position)
    hue = np.bincount(lo, weights=chroma * (1 - frac), minlength=bins) + np.bincount((lo + 1) % bins,
        weights=chroma * frac, minlength=bins)
    mass = chroma.mean()
    confidence = mass / (mass + BODY_CONFIG['conditional_confidence_tau'])
    if hue.sum() > 0:
        hue = hue / hue.sum() * confidence
    v = np.minimum(pixels[:, 2].astype(int) * nb // 256, nb - 1)
    neutral = np.bincount(v, weights=1 - chroma, minlength=nb)
    if neutral.sum() == 0:
        neutral = np.bincount(v, minlength=nb).astype(float)
    neutral = neutral / neutral.sum() * (1 - confidence)
    result = np.concatenate((hue, neutral))
    if not np.isclose(result.sum(), 1, atol=1e-12) or not np.isfinite(result).all():
        raise ValueError('Invalid conditional hue histogram')
    return result

def extract(rgb, mask):
    """Trích cả 6 bộ đặc trưng (727 số) cho một ảnh RGB 400x300 và mask 0/255.
    Thứ tự: global_color(128), regions(384), shape(9), glcm(4), joint(192), body_conditional(10).
    C10 chỉ lấy phần chai từ 25% chiều cao hộp bao trở xuống (bỏ cổ/nắp).
    """
    validate(mask)
    if rgb.dtype != np.uint8 or rgb.shape != mask.shape + (3,):
        raise ValueError('Expected aligned RGB uint8 and binary mask')
    base = compute_color_shape_features(rgb, mask)
    body = mask.copy()
    _, y, _, height = tcd.hop_bao(mask)
    body[:y + int(height * 0.25)] = 0
    hsv = tcd.rgb_sang_hsv(rgb)
    raw = dict(global_color=np.asarray(base['hsv_global']['vector']), regions=np.asarray(base['hsv_regions']['vector']),
        shape=np.asarray(base['shape']['vector']), glcm=np.asarray(compute_glcm(rgb, mask)['vector']),
        joint=pwh_joint_rgb(rgb, mask), body_conditional=conditional_profile(hsv[body != 0]))
    validate_raw(raw)
    return raw

def validate_raw(raw):
    if set(raw) != set(KEYS):
        raise ValueError('Expected exactly six descriptor blocks')
    for key, dimension in zip(KEYS, DIMENSIONS):
        value = np.asarray(raw[key], dtype=np.float64)
        if value.shape[-1:] != (dimension,) or not np.isfinite(value).all():
            raise ValueError('Invalid descriptor: ' + key)
        if key not in ('shape', 'glcm'):
            expected = 3 if key in ('regions', 'joint') else 1
            if np.any(value < 0) or not np.allclose(value.sum(axis=-1), expected, atol=1e-12, rtol=0):
                raise ValueError('Invalid histogram mass: ' + key)

def transform(raw, scalers):
    """Chuẩn hóa vector thô bằng tham số đã fit trên 500 ảnh kho: z = (F - mean) / std / s_b.
    """
    validate_raw(raw)
    result = {}
    for key in KEYS:
        scaler = scalers[key]
        mean, std = (np.asarray(scaler['mean']), np.asarray(scaler['std']))
        scale = scaler['scale']
        if mean.shape != (DIMENSIONS[KEYS.index(key)],) or std.shape != mean.shape:
            raise ValueError('Invalid scaler dimensions: ' + key)
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0) or (not np.isfinite(scale)) or (scale <= 0):
            raise ValueError('Invalid scaler values: ' + key)
        result[key] = (np.asarray(raw[key], dtype=np.float64) - mean) / std / scale
    return result

def fit(raw):
    """Fit tham số chuẩn hóa trên kho (chỉ dùng 500 ảnh kho):
    - Shape9, GLCM4: z-score từng chiều (mean, std).
    - Mọi bộ: s_b = trung vị khoảng cách dương giữa mọi cặp ảnh (L1 cho màu, L2 cho shape/GLCM),
      để khoảng cách các bộ có cùng thang trước khi cộng trọng số.
    """
    validate_raw(raw)
    scalers = {}
    for key in KEYS:
        value = np.asarray(raw[key], dtype=np.float64)
        if value.ndim != 2 or len(value) < 2:
            raise ValueError('Scaler fitting requires a corpus matrix')
        mean = value.mean(0) if key in ('shape', 'glcm') else np.zeros(value.shape[1])
        std = value.std(0) if key in ('shape', 'glcm') else np.ones(value.shape[1])
        std[std <= 1e-12] = 1
        normalized = (value - mean) / std
        positive = []
        for i in range(len(value) - 1):
            d = tcd.khoang_cach_l2(normalized[i + 1:], normalized[i]) if key in ('shape', 'glcm') \
                else tcd.khoang_cach_l1(normalized[i + 1:], normalized[i])
            positive.extend(d[d > 0].tolist())
        scalers[key] = dict(mean=mean.tolist(), std=std.tolist(), scale=float(tcd.trung_vi(positive)) if positive else 1.0)
    return scalers

def pack(blocks):
    """Gộp 3 bộ màu theo dải (HSV384, PWH192, C10) thành một khối 'pwh' đã nhân trọng số,
    để VP-tree chỉ cần 4 khối: hsv, pwh, shape, glcm (kết quả D giống hệt cộng 6 bộ).
    """
    total = WEIGHTS[1] + WEIGHTS[4] + WEIGHTS[5]
    return dict(hsv=blocks['global_color'], pwh=np.concatenate([blocks['regions'] * (WEIGHTS[1] / total),
        blocks['joint'] * (WEIGHTS[4] / total), blocks['body_conditional'] * (WEIGHTS[5] / total)],
        axis=-1), shape=blocks['shape'], glcm=blocks['glcm'])

def contributions(corpus, query):
    """Đóng góp của từng bộ vào D: trọng số * khoảng cách (L1 hoặc L2). Tổng 6 cột = D.
    """
    values = []
    for key, weight in zip(KEYS, WEIGHTS):
        d = tcd.khoang_cach_l2(corpus[key], query[key]) if key in ('shape', 'glcm') \
            else tcd.khoang_cach_l1(corpus[key], query[key])
        values.append(d * weight)
    return np.asarray(values).T

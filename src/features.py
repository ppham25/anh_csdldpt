# Trích 6 bộ đặc trưng, tổng 727 số
# Thứ tự trong KEYS: HSV128, HSV384, Shape9, GLCM4, PWH192, C10
import numpy as np
from image_processing import validate
import tu_cai_dat as tcd
ATOL = 1e-06
KEYS = ('global_color', 'regions', 'shape', 'glcm', 'joint', 'body_conditional')
DIMENSIONS = (128, 384, 9, 4, 192, 10)
WEIGHTS = (0.1, 0.1, 0.25, 0.05, 0.2, 0.3)  # trọng số từng bộ khi tính D
CONFIG = {'channels': [0, 1, 2], 'hist_size': [8, 4, 4], 'ranges': [0, 180, 0, 256, 0, 256]}

# HSV128, HSV384: histogram của một vùng, chia cho số pixel nên tổng = 1
def region_histogram(hsv, region_mask, region_name, start, end):
    n_pixels = int(np.count_nonzero(region_mask))
    if n_pixels == 0:
        raise ValueError(f'Vùng {region_name} [{start}, {end}) không có pixel vật thể')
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

# GLCM4: đếm cặp mức xám cạnh nhau theo một hướng, cả 2 pixel phải nằm trong mask
def glcm_direction(quantized, foreground, dx, dy):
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

# GLCM4: xám 16 mức, 4 hướng, tính contrast, homogeneity, energy, correlation rồi lấy trung bình
def compute_glcm(rgb, mask):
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

# Tính HSV128 (cả chai), HSV384 (3 dải) và Shape9
def compute_color_shape_features(rgb, mask):
    height, width = mask.shape
    n = int(np.count_nonzero(mask))
    ys, xs = np.nonzero(mask)
    x_min, x_max, y_min, y_max = map(int, (xs.min(), xs.max(), ys.min(), ys.max()))
    w, h = (x_max - x_min + 1, y_max - y_min + 1)
    if h < 3:
        raise ValueError('Mask bbox height is less than three pixels')
    hsv = tcd.rgb_sang_hsv(rgb)
    global_hist = region_histogram(hsv, mask, 'global', 0, height)
    # chia chai thành 3 dải trên, giữa, dưới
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
    # Shape9 = rộng/cao, độ lấp đầy hộp bao, 7 moment Hu lấy log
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

# PWH192: mỗi pixel bỏ phiếu cho 64 màu đại diện, màu càng gần phiếu càng lớn, làm trên 3 dải
def pwh_joint_rgb(rgb, mask, chunk_size=1024):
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

# C10: màu thân chai = 6 ô Hue (pixel có màu) + 4 ô độ sáng (pixel xám, trắng, đen)
def conditional_profile(pixels):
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

# Trích đặc trưng: tính cả 6 bộ cho 1 ảnh
def extract(rgb, mask):
    validate(mask)
    if rgb.dtype != np.uint8 or rgb.shape != mask.shape + (3,):
        raise ValueError('Expected aligned RGB uint8 and binary mask')
    base = compute_color_shape_features(rgb, mask)
    body = mask.copy()
    _, y, _, height = tcd.hop_bao(mask)
    body[:y + int(height * 0.25)] = 0  # C10 bỏ 25% phía trên (nắp, cổ)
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

# Chuẩn hóa vector theo tham số của kho: (x - mean) / std / scale
def transform(raw, scalers):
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

# Tính tham số chuẩn hóa từ 500 ảnh kho: shape và glcm dùng z-score,
# scale = trung vị khoảng cách giữa các cặp ảnh để 6 bộ cùng thang
def fit(raw):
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

# Gộp HSV384, PWH192, C10 thành một khối 'pwh' (đã nhân trọng số) cho VP-tree
def pack(blocks):
    total = WEIGHTS[1] + WEIGHTS[4] + WEIGHTS[5]
    return dict(hsv=blocks['global_color'], pwh=np.concatenate([blocks['regions'] * (WEIGHTS[1] / total),
        blocks['joint'] * (WEIGHTS[4] / total), blocks['body_conditional'] * (WEIGHTS[5] / total)],
        axis=-1), shape=blocks['shape'], glcm=blocks['glcm'])

# Mỗi bộ đóng góp bao nhiêu vào D
def contributions(corpus, query):
    values = []
    for key, weight in zip(KEYS, WEIGHTS):
        d = tcd.khoang_cach_l2(corpus[key], query[key]) if key in ('shape', 'glcm') \
            else tcd.khoang_cach_l1(corpus[key], query[key])
        values.append(d * weight)
    return np.asarray(values).T

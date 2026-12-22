# Đọc ảnh, đưa về 300x400, tách nền, xử lý mask
import hashlib
import os
from pathlib import Path
from importlib.metadata import version
import numpy as np
from PIL import Image, ImageOps
import tu_cai_dat as tcd
ROOT = Path(__file__).resolve().parents[1]

def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

# Chốt mask: có lỗ kín thì xem danh sách đã rà, chưa có thì hỏi người dùng
def resolve_mask(mask, rgb, catalog, choice=None):
    validate(mask)
    filled = fill_enclosed(mask)
    if np.array_equal(mask, filled):
        return (mask.copy(), 'no_enclosed_holes')
    key = array_hash(mask) + ':' + array_hash(rgb)
    if key in catalog:
        return (apply_policy(mask, 'fill_reviewed_v1', catalog[key]['protected_holes']), 'reviewed_catalog')
    if choice == 'keep':
        return (mask.copy(), 'user_keep')
    if choice == 'fill':
        return (filled, 'user_fill')
    if choice is not None:
        raise ValueError('Invalid mask review choice')
    return (None, 'needs_mask_review')

# Đọc ảnh truy vấn (và mask nếu có), đưa về khung 300x400
def read_query(image, mask=None):
    from database import file_hash
    image = Path(image).resolve()
    source_hash = file_hash(image)
    with Image.open(image) as opened:
        rgb = np.array(oriented_rgb(opened))
    transform = canvas_transform((rgb.shape[1], rgb.shape[0]), preserve_standard=True)
    working = apply_canvas(rgb, transform)
    raw = None
    provenance = dict(source_path=str(image), source_sha256=source_hash, canvas=transform)
    if mask:
        mask = Path(mask).resolve()
        mask_hash = file_hash(mask)
        with Image.open(mask) as opened:
            if opened.mode != 'L' or opened.size != (rgb.shape[1], rgb.shape[0]):
                raise ValueError('Mask must be L, binary, and match the EXIF-oriented image size')
            raw = np.array(opened)
        validate(raw)
        raw = apply_canvas(raw, transform, mask=True)
        provenance.update(mask_source=str(mask), mask_sha256=mask_hash)
        if file_hash(mask) != mask_hash:
            raise ValueError('Supplied mask changed during preparation')
    if file_hash(image) != source_hash:
        raise ValueError('Source image changed during preparation')
    return (working, raw, provenance)

# Tách nền bằng BiRefNet (thư viện, tùy chọn), chỉ dùng model đã tải về máy
def local_cpu_session():
    import onnxruntime as ort
    from rembg import remove
    from rembg.sessions.birefnet_general import BiRefNetSessionGeneral
    from database import read_json, file_hash
    folder = ROOT / 'data/models'
    metadata = read_json(folder / 'model_info.json')
    path = (folder / metadata['filename']).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise RuntimeError('Missing data/models/birefnet-general.onnx')
    if path.stat().st_size != metadata['bytes'] or file_hash(path) != metadata['sha256']:
        raise ValueError('Local segmentation model checksum differs')

    class LocalGeneral(BiRefNetSessionGeneral):

        @classmethod
        def download_models(cls, *args, **kwargs):
            return str(path)
    options = ort.SessionOptions()
    if 'OMP_NUM_THREADS' in os.environ:
        options.inter_op_num_threads = options.intra_op_num_threads = int(os.environ['OMP_NUM_THREADS'])
    session = LocalGeneral('birefnet-general', options, providers=['CPUExecutionProvider'])
    if session.inner_session.get_providers() != ['CPUExecutionProvider']:
        raise RuntimeError('Expected CPUExecutionProvider only')
    return (session, remove, dict(model_path=str(path), model_sha256=metadata['sha256'],
        rembg_version=version('rembg'), onnxruntime_version=version('onnxruntime')))

def predict_mask(rgb, session, remove):
    if session.inner_session.get_providers() != ['CPUExecutionProvider']:
        raise RuntimeError('Expected CPUExecutionProvider only')
    soft = remove(Image.fromarray(rgb), session=session, only_mask=True, alpha_matting=False,
        post_process_mask=False, decontaminate=False, vitmatte=False)
    if not isinstance(soft, Image.Image) or soft.mode != 'L' or soft.size != (rgb.shape[1], rgb.shape[0]):
        raise ValueError('Segmentation returned invalid mask dimensions/mode')
    binary = (np.asarray(soft) >= 128).astype(np.uint8) * np.uint8(255)
    validate(binary)
    return binary

def oriented_rgb(image):
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in ('RGBA', 'LA') or 'transparency' in oriented.info:
        rgba = oriented.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    return oriented.convert('RGB')

# Co ảnh giữ nguyên tỉ lệ, đặt giữa khung trắng 300x400
def canvas_transform(size, preserve_standard=False):
    w, h = size
    if w <= 0 or h <= 0:
        raise ValueError('Image dimensions must be positive')
    identity = preserve_standard and (w, h) == (300, 400)
    scale = 1.0 if identity else min(300 * 0.88 / w, 400 * 0.88 / h)
    new_w, new_h = (w, h) if identity else (max(1, int(w * scale)), max(1, int(h * scale)))
    return {'input_size': [w, h], 'output_size': [300, 400], 'resized_size': [new_w, new_h],
        'offset_xy': [(300 - new_w) // 2, (400 - new_h) // 2], 'scale': scale, 'identity': identity,
        'content_fraction': 0.88, 'rounding': 'max(1, int(dimension * scale))', 'placement': 'center, floor offset',
        'rgb_interpolation': 'none' if identity else 'PIL.BOX', 'mask_interpolation': 'none' if identity else 'PIL.NEAREST',
        'rgb_background': [255, 255, 255], 'mask_background': 0}

def apply_canvas(array, transform, mask=False):
    if array.shape[:2] != tuple(reversed(transform['input_size'])):
        raise ValueError('Image/mask dimensions differ from canvas transform')
    if transform['identity']:
        return array.copy()
    w, h = transform['resized_size']
    x, y = transform['offset_xy']
    # mask dùng NEAREST để vẫn chỉ có 0 và 255
    resized = np.array(Image.fromarray(array).resize((w, h), Image.NEAREST if mask else Image.BOX))
    canvas = np.full((400, 300) if mask else (400, 300, 3), 0 if mask else 255, dtype=np.uint8)
    canvas[y:y + h, x:x + w] = resized
    return canvas

def validate(mask):
    if mask.dtype != np.uint8 or mask.ndim != 2 or (not np.isin(mask, [0, 255]).all()) or (not np.any(mask)):
        raise ValueError('Expected nonempty uint8 binary mask')

def fill_enclosed(mask):
    # Lấp lỗ: loang nền từ góc ảnh, chỗ nền không loang tới là lỗ trong chai
    validate(mask)
    padded = np.pad(mask, 1).astype(np.uint8)
    nen_ngoai = tcd.loang(padded, 0, 0)
    filled = np.where(nen_ngoai, padded, np.uint8(255)).astype(np.uint8)[1:-1, 1:-1]
    if not np.all(filled[mask != 0] == 255) or tcd.hop_bao(filled) != tcd.hop_bao(mask):
        raise AssertionError('Hole filling changed foreground/bbox')
    return filled

def apply_policy(mask, policy, protected_holes=()):
    if policy not in ('original', 'fill_reviewed_v1'):
        raise ValueError('Unknown mask policy')
    validate(mask)
    if policy == 'original':
        return mask.copy()
    filled = fill_enclosed(mask)
    holes = (filled != mask).astype(np.uint8)
    labels = tcd.gan_nhan_lien_thong(holes)
    for x, y in protected_holes:
        if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]) or labels[y, x] == 0:
            raise ValueError('Reviewed protected seed no longer belongs to an enclosed hole')
        filled[labels == labels[y, x]] = 0
    return filled

# Các hàm tách nền tự viết, hợp với ảnh nền trơn
def nguong_otsu(gia_tri, so_muc=256):
    # Otsu: chọn ngưỡng để phương sai giữa 2 nhóm lớn nhất
    hist = np.zeros(so_muc, dtype=np.float64)
    for g in gia_tri.ravel():
        hist[g] += 1
    tong = hist.sum()
    muc = np.arange(so_muc, dtype=np.float64)
    tong_gia_tri = float(np.sum(muc * hist))
    w0 = 0.0
    s0 = 0.0
    tot_nhat, nguong = -1.0, 0
    for t in range(so_muc - 1):
        w0 += hist[t]
        s0 += t * hist[t]
        w1 = tong - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = s0 / w0
        mu1 = (tong_gia_tri - s0) / w1
        phuong_sai = w0 * w1 * (mu0 - mu1) ** 2
        if phuong_sai > tot_nhat:
            tot_nhat, nguong = phuong_sai, t
    return nguong


def gian_no(anh, r):
    cao, rong = anh.shape
    dem = np.pad(anh, r)
    kq = np.zeros_like(anh)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            kq |= dem[dy:dy + cao, dx:dx + rong]
    return kq


def co_lai(anh, r):
    return 1 - gian_no(1 - anh, r)


# Tách nền: ra mask 0/255 (255 là chai)
def tach_nen_tu_viet(rgb, canvas=None, vien=3, r_dong=4):
    # ảnh đã đặt vào khung trắng thì chỉ xét phần ảnh thật, không lấy màu khung làm màu nền
    x, y, w, h = 0, 0, rgb.shape[1], rgb.shape[0]
    if canvas is not None:
        x, y = canvas['offset_xy']
        w, h = canvas['resized_size']
    anh = rgb[y:y + h, x:x + w].astype(np.float64)
    # màu nền = trung vị màu các pixel sát viền ảnh
    vien_anh = np.concatenate([anh[:vien].reshape(-1, 3), anh[-vien:].reshape(-1, 3),
        anh[:, :vien].reshape(-1, 3), anh[:, -vien:].reshape(-1, 3)])
    mau_nen = np.array([tcd.trung_vi(vien_anh[:, k].tolist()) for k in range(3)])
    khoang_cach = np.sqrt(np.sum((anh - mau_nen) ** 2, axis=2))
    muc = np.minimum(255, (khoang_cach * 255 / 441.7).astype(np.int64))  # 441.7 là khoảng cách RGB lớn nhất
    # pixel khác màu nền nhiều hơn ngưỡng thì là chai
    t = nguong_otsu(muc)
    vat_the = (muc > t).astype(np.uint8)
    if not vat_the.any():
        raise ValueError('Không tách được vật thể khỏi nền; hãy cung cấp mask')
    # phép đóng để nối các mảnh bị đứt, rồi giữ vùng lớn nhất
    vat_the = co_lai(gian_no(vat_the, r_dong), r_dong)
    nhan = tcd.gan_nhan_lien_thong(vat_the)
    dem = np.bincount(nhan.ravel())
    dem[0] = 0
    vung_chai = np.where(nhan == int(np.argmax(dem)), 255, 0).astype(np.uint8)
    if vung_chai.all():
        raise ValueError('Mask phủ kín ảnh; nền quá phức tạp, hãy cung cấp mask')
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[y:y + h, x:x + w] = vung_chai
    return fill_enclosed(mask)

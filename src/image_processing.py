"""RGB canvas, binary masks, reviewed holes and local CPU segmentation."""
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

def local_cpu_session():
    """The overridden loader can only return the bundled file; no downloader runs."""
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
    # Co ảnh (bước tiền xử lý): mask dùng láng giềng gần nhất để giữ 0/255
    resized = np.array(Image.fromarray(array).resize((w, h), Image.NEAREST if mask else Image.BOX))
    canvas = np.full((400, 300) if mask else (400, 300, 3), 0 if mask else 255, dtype=np.uint8)
    canvas[y:y + h, x:x + w] = resized
    return canvas

def validate(mask):
    if mask.dtype != np.uint8 or mask.ndim != 2 or (not np.isin(mask, [0, 255]).all()) or (not np.any(mask)):
        raise ValueError('Expected nonempty uint8 binary mask')

def fill_enclosed(mask):
    """Lấp lỗ kín: nền không nối được ra viền ảnh thì là lỗ bên trong chai.

    Thêm 1 pixel nền quanh ảnh, loang (BFS, liên thông 4) từ góc (0, 0) để
    tìm nền ngoài. Pixel nền nào không được loang tới thì gán thành 255.
    """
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

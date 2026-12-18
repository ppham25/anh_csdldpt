"""Tìm Top-5 ảnh giống nhất theo khoảng cách C70 bằng VP-tree (tự cài đặt).

Mỗi truy vấn: trích đặc trưng -> chuẩn hóa -> tìm 5 láng giềng trên cây ->
quét toàn bộ để đối chiếu -> xuất kết quả xếp theo D tăng dần (S giảm dần).
C100-C70 (tùy chọn): lọc 100 ảnh gần nhất về màu rồi xếp lại bằng C70.
"""
import copy
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import features
import image_processing as imaging
import tu_cai_dat as tcd
from database import Repository, read_json, write_json, identity, file_hash
BLOCKS = ('hsv', 'pwh', 'shape', 'glcm')
WEIGHTS = (0.1, 0.6, 0.25, 0.05)

def components(q, x):
    """Khoảng cách từng khối: L1 cho histogram màu, L2 cho hình dạng và GLCM.
    """
    return [float(tcd.khoang_cach_l1(q[k], x[k])) if k in ('hsv', 'pwh') else float(tcd.khoang_cach_l2(q[k], x[k])) for k in BLOCKS]

def distance(q, x, weights=WEIGHTS):
    """Khoảng cách tổng hợp C70: D = tổng (trọng số khối * khoảng cách khối). D nhỏ = giống hơn.
    """
    return float(sum((w * d for w, d in zip(weights, components(q, x)))))

class VPTree:
    """Cây điểm mốc (vantage-point tree) để tìm k láng giềng gần nhất.

    Dựng cây: chọn một điểm mốc p, tính D từ p tới các điểm còn lại, lấy trung vị r.
      Điểm có D < r vào nhánh trái (trong), còn lại vào nhánh phải (ngoài). Đệ quy.
      Giống cây k-d (bài 7) ở chỗ mỗi nút chia đôi tập dữ liệu, nhưng chia theo
      khoảng cách tới điểm mốc thay vì theo một trục tọa độ.
    Tìm kiếm: đi xuống nhánh chứa truy vấn trước; chỉ duyệt nhánh còn lại khi
      bất đẳng thức tam giác cho thấy nhánh đó có thể chứa điểm gần hơn kết quả thứ k.
    """

    def __init__(self, blocks, ids, weights=WEIGHTS, root=None):
        self.blocks, self.ids = (blocks, ids)
        self.weights = tuple(weights)
        if len(ids) != len(set(ids)) or len(weights) != 4 or any((w <= 0 for w in weights)):
            raise ValueError('Unique IDs and positive weights required')
        if any((len(blocks[k]) != len(ids) for k in BLOCKS)):
            raise ValueError('Corpus block length mismatch')
        self.root = self._build(list(range(len(ids)))) if root is None else root

    def point(self, i):
        return {k: self.blocks[k][i] for k in BLOCKS}

    def _build(self, indices):
        if not indices:
            return None
        p = indices[-1]
        rest = sorted(((distance(self.point(p), self.point(i), self.weights), self.ids[i],
            i) for i in indices[:-1]))
        split = len(rest) // 2
        radius = rest[split][0] if rest else 0.0
        return dict(p=p, r=radius, left=self._build([v[2] for v in rest[:split]]), right=self._build([v[2] for v in rest[split:]]))

    def query(self, q, k=5, excluded=()):
        excluded, best, calls = (set(excluded), [], 0)

        def visit(node):
            nonlocal calls
            if node is None:
                return
            i = node['p']
            d = distance(q, self.point(i), self.weights)
            calls += 1
            if self.ids[i] not in excluded:
                best.append((d, self.ids[i], i))
                best.sort()
                del best[k:]
            tau = best[-1][0] if len(best) == k else float('inf')
            eps = 1e-12 * max(1.0, d, node['r'])
            if d < node['r']:
                if d - tau <= node['r'] + eps:
                    visit(node['left'])
                tau = best[-1][0] if len(best) == k else float('inf')
                if d + tau >= node['r'] - eps:
                    visit(node['right'])
            else:
                if d + tau >= node['r'] - eps:
                    visit(node['right'])
                tau = best[-1][0] if len(best) == k else float('inf')
                if d - tau <= node['r'] + eps:
                    visit(node['left'])
        if k < 1:
            raise ValueError('k must be positive')
        visit(self.root)
        return (best, calls)

    def brute(self, q, k=5, excluded=()):
        blocked = set(excluded)
        result = sorted(((distance(q, self.point(i), self.weights), key, i) for i, key in enumerate(self.ids) if key not in blocked))
        return (result[:k], len(result))

def color_point(packed):
    return dict(hsv=np.asarray(packed['hsv']) / 7, pwh=np.asarray(packed['pwh']) * (6 / 7),
        shape=np.zeros_like(packed['shape']), glcm=np.zeros_like(packed['glcm']))

class Cascade:

    def __init__(self, final_tree, color_tree=None, limit=100):
        if limit < 5:
            raise ValueError('Candidate limit must be at least five')
        self.final = final_tree
        self.limit = limit
        self.color = color_tree or VPTree(color_point(final_tree.blocks), final_tree.ids, [1, 1, 1, 1])
        self.last = None

    def _rerank(self, point, candidates, k):
        return sorted(((distance(point, self.final.point(i), self.final.weights), key,
            i) for _, key, i in candidates))[:k]

    def query(self, point, k=5, excluded=()):
        candidates, calls = self.color.query(color_point(point), k=self.limit, excluded=excluded)
        result = self._rerank(point, candidates, k)
        self.last = dict(color_candidate_limit=self.limit, candidate_count=len(candidates),
            color_distance_calls=calls, final_distance_calls=len(candidates), candidates=[dict(image_id=key,
            color_distance=distance) for distance, key, _ in candidates], guarantee='Exact color top-100, then exact C70 top-5 within candidates; not global C70 top-5.')
        return (result, calls + len(candidates))

    def brute(self, point, k=5, excluded=()):
        candidates, calls = self.color.brute(color_point(point), k=self.limit, excluded=excluded)
        return (self._rerank(point, candidates, k), calls + len(candidates))

def stamp(paths):
    return tuple(((str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else (str(p),
        None, None) for p in sorted(set(paths))))

def preview(folder, rgb, mask, review=False):
    overlay = rgb.copy()
    if review:
        overlay[imaging.fill_enclosed(mask) != mask] = [255, 0, 0]
        Image.fromarray(overlay).save(folder / 'mask_review.jpg')
    else:
        foreground = mask != 0
        overlay[foreground] = np.rint(0.6 * rgb[foreground] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
        Image.fromarray(overlay).save(folder / 'query_overlay.png')

def render_top5(folder, rgb, top5, repository):
    canvas = Image.new('RGB', (1200, 455), 'white')
    draw = ImageDraw.Draw(canvas)
    pictures = [('QUERY', Image.fromarray(rgb))]
    for rank, item in enumerate(top5, 1):
        with Image.open(repository.asset(item['image_id'])) as opened:
            pictures.append((f"{rank}. {item['image_id']}\nS={1.0 / (1.0 + item['distance']):.4f}  D={item['distance']:.4f}", opened.convert('RGB')))
    for index, (label, picture) in enumerate(pictures):
        thumb = ImageOps.contain(picture, (190, 385))
        canvas.paste(thumb, (index * 200 + (200 - thumb.width) // 2, 60))
        draw.text((index * 200 + 8, 10), label, fill='black')
    canvas.save(folder / 'top5.jpg', quality=95)

class SearchEngine:
    """One GUI session, two bounded LRU caches, no cached ranking results."""

    def __init__(self, mongodb=False, runtime=None, capacity=8):
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.mongodb, self.runtime, self.capacity = (mongodb, runtime, capacity)
        self.repository = None
        self.tree = self.cascade = self.blocks = None
        self.masks, self.feature_cache = (OrderedDict(), OrderedDict())
        self.session = None
        self.model_stamp = None
        self.version_stamp = None
        self.code_stamp = stamp(Path(__file__).parent.glob('*.py'))
        self.stats = {}

    def load(self):
        if stamp(Path(__file__).parent.glob('*.py')) != self.code_stamp:
            raise RuntimeError('Mã nguồn đã thay đổi; hãy đóng và mở lại demo.')
        data = Path(__file__).resolve().parents[1] / 'data'
        runtime = Path(self.runtime).resolve() if self.runtime else data / 'runtime.json'
        current = stamp([runtime, runtime.with_suffix('.sha256'), data / 'manifest.csv'])
        hit = self.repository is not None and current == self.version_stamp
        self.stats = dict(runtime_cache_hit=hit, mask_cache_hit=False, feature_cache_hit=False,
            model_session_reused=False, cache_capacity=self.capacity)
        if not hit:
            if self.repository is not None:
                self.repository.close()
            self.repository = None
            self.tree = self.cascade = None
            self.feature_cache.clear()
            repository = Repository(self.mongodb, self.runtime)
            try:
                d = repository.snapshot
                raw = {k: np.asarray([r['features'][k] for r in d['records']]) for k in features.KEYS}
                self.blocks = features.transform(raw, d['scalers'])
                packed = features.pack(self.blocks)
                for key in BLOCKS:
                    if not np.allclose(packed[key], d['blocks'][key], atol=1e-12, rtol=0):
                        raise ValueError('Packed runtime vectors differ: ' + key)
                tree = VPTree({k: np.asarray(v) for k, v in d['blocks'].items()}, d['ids'],
                    d['kernel_weights'], d['tree'])
            except Exception:
                repository.close()
                raise
            self.repository, self.tree = (repository, tree)
            self.version_stamp = current
        self.repository.check_database()
        return (self.repository, self.tree)

    def put(self, cache, key, value):
        cache[key] = copy.deepcopy(value)
        cache.move_to_end(key)
        while len(cache) > self.capacity:
            cache.popitem(last=False)

    def automatic_mask(self, rgb, timings):
        folder = Path(__file__).resolve().parents[1] / 'data/models'
        current = stamp([folder / 'birefnet-general.onnx', folder / 'model_info.json'])
        if current != self.model_stamp:
            self.session = None
            self.masks.clear()
            self.model_stamp = current
        key = (imaging.array_hash(rgb), current, 128)
        if key in self.masks:
            self.masks.move_to_end(key)
            self.stats['mask_cache_hit'] = True
            self.stats['model_session_reused'] = self.session is not None
            timings.update(model_initialization_seconds=0.0, model_inference_seconds=0.0)
            return self.masks[key].copy()
        started = perf_counter()
        self.stats['model_session_reused'] = self.session is not None
        if self.session is None:
            self.session = imaging.local_cpu_session()
        timings['model_initialization_seconds'] = perf_counter() - started
        started = perf_counter()
        mask = imaging.predict_mask(rgb, self.session[0], self.session[1])
        timings['model_inference_seconds'] = perf_counter() - started
        self.put(self.masks, key, mask)
        return mask.copy()

    def extract(self, rgb, mask):
        key = (self.repository.sid, imaging.array_hash(rgb), imaging.array_hash(mask))
        if key in self.feature_cache:
            self.feature_cache.move_to_end(key)
            self.stats['feature_cache_hit'] = True
            return copy.deepcopy(self.feature_cache[key])
        raw = features.extract(rgb, mask)
        self.put(self.feature_cache, key, raw)
        return raw

    def rank(self, raw, source_sha256, cascade=False):
        repository, tree = (self.repository, self.tree)
        query = features.transform(raw, repository.snapshot['scalers'])
        point = features.pack(query)
        excluded = [r['id'] for r in repository.snapshot['records'] if r['sha'] == source_sha256]
        if cascade:
            if self.cascade is None:
                self.cascade = Cascade(tree)
            tree = self.cascade
        started = perf_counter()
        actual, calls = tree.query(point, excluded=excluded)
        seconds = perf_counter() - started
        expected, _ = tree.brute(point, excluded=excluded)
        if [v[1] for v in actual] != [v[1] for v in expected] or not np.allclose([v[0] for v in actual],
            [v[0] for v in expected], atol=1e-12, rtol=0):
            raise AssertionError('VP-tree and exhaustive search differ')
        parts = features.contributions(self.blocks, query)
        top5 = []
        for distance_value, key, index in actual:
            if not np.isclose(parts[index].sum(), distance_value, atol=1e-12, rtol=0):
                raise AssertionError('Descriptor contributions do not sum to D')
            # Độ tương đồng S = 1 / (1 + D): D càng nhỏ thì S càng gần 1.
            # Top-5 xếp D tăng dần, tức là S giảm dần như đề yêu cầu.
            top5.append(dict(image_id=key, distance=distance_value, similarity=1.0 / (1.0 + distance_value),
                contributions=dict(zip(features.KEYS,
                parts[index].tolist()))))
        return dict(top5=top5, excluded=excluded, distance_calls=calls, search_seconds=seconds,
            brute_force_verified=True, candidate_stage=copy.deepcopy(tree.last) if cascade else None)

    def search(self, image=None, mask=None, output=None, prepared=None, mask_choice=None, cascade=False,
               segmentation='birefnet'):
        started = perf_counter()
        repository, _ = self.load()
        timings = dict(snapshot_load_seconds=perf_counter() - started)
        out = Path(output).resolve()
        method = 'C100-C70' if cascade else 'C70'
        if segmentation not in ('tu_viet', 'birefnet'):
            raise ValueError('segmentation must be tu_viet or birefnet')
        if prepared:
            if Path(prepared).resolve() != out:
                raise ValueError('Prepared/output directories differ')
            if read_json(out / 'results.json')['state'] != 'needs_mask_review':
                raise ValueError('Query is not pending review')
            meta = read_json(out / 'review_meta.json')
            if identity(meta) != (out / 'review_meta.sha256').read_text().strip():
                raise ValueError('Prepared metadata changed')
            if meta['runtime_id'] != repository.sid or meta['method'] != method:
                raise ValueError('Prepared runtime or retrieval method changed')
            for name, digest in meta['artifacts'].items():
                if file_hash(out / name) != digest:
                    raise ValueError('Prepared query artifact changed')
            with Image.open(out / 'query_working.png') as opened:
                rgb = np.array(opened.convert('RGB'))
            with Image.open(out / 'query_mask_raw.png') as opened:
                raw_mask = np.array(opened)
            provenance = meta['provenance']
            timings['prior_preparation_seconds'] = meta['active_seconds']
        else:
            if not image:
                raise ValueError('--image is required for a new query')
            if out.exists():
                raise ValueError('Use a new output directory for each query')
            rgb, raw_mask, provenance = imaging.read_query(image, mask)
            t = perf_counter()
            if raw_mask is None and segmentation == 'tu_viet':
                # Tách nền bằng thuật toán nhóm tự viết (màu nền + Otsu + liên thông)
                raw_mask = imaging.tach_nen_tu_viet(rgb)
                provenance['segmentation'] = dict(method='tu_viet_otsu')
            elif raw_mask is None:
                raw_mask = self.automatic_mask(rgb, timings)
                provenance['segmentation'] = self.session[2]
            timings['mask_and_model_seconds'] = perf_counter() - t
            out.mkdir(parents=True)
            Image.fromarray(rgb).save(out / 'query_working.png')
            Image.fromarray(raw_mask).save(out / 'query_mask_raw.png')
        final, decision = imaging.resolve_mask(raw_mask, rgb, repository.snapshot['known_masks'], mask_choice)
        if final is None:
            preview(out, rgb, raw_mask, review=True)
            meta = dict(runtime_id=repository.sid, method=method, provenance=provenance,
                active_seconds=perf_counter() - started, artifacts={name: file_hash(out / name) for name in ('query_working.png',
                'query_mask_raw.png')})
            write_json(out / 'review_meta.json', meta)
            (out / 'review_meta.sha256').write_text(identity(meta))
            result = dict(state='needs_mask_review', method=method, runtime_id=repository.sid,
                query=provenance)
        else:
            Image.fromarray(final).save(out / 'query_mask.png')
            t = perf_counter()
            raw = self.extract(rgb, final)
            timings['feature_extraction_seconds'] = perf_counter() - t
            ranking = self.rank(raw, provenance['source_sha256'], cascade)
            preview(out, rgb, final)
            render_top5(out, rgb, ranking['top5'], repository)
            serialized = {k: v.tolist() for k, v in raw.items()}
            write_json(out / 'query_features.json', dict(raw=serialized, mask_decision=decision,
                provenance=provenance))
            result = dict(state='success', method=method, runtime_id=repository.sid, source='MongoDB' if self.mongodb else 'local',
                query=provenance, query_raw=serialized, mask_decision=decision, **ranking)
        result.update(timings=timings, acceleration=copy.deepcopy(self.stats), processing_until_result_export_seconds=perf_counter() - started)
        write_json(out / 'results.json', result)
        return result

    def close(self):
        if self.repository is not None:
            self.repository.close()
        self.repository = self.tree = self.cascade = self.session = None
        self.masks.clear()
        self.feature_cache.clear()

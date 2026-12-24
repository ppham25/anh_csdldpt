# Đọc dữ liệu và lưu vào MongoDB
# 3 collection: images (ảnh gốc + mask), pwh_body_features (đặc trưng), pwh_body_indexes (chuẩn hóa + VP-tree)
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import image_processing as imaging
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DATABASE = 'wine_cbir_trial'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def identity(value):
    # mã snapshot = SHA-256 của nội dung
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

class Repository:

    def __init__(self, mongodb=False, runtime=None):
        self.data = DATA
        self.path = Path(runtime).resolve() if runtime else DATA / 'runtime.json'
        self.mongodb = mongodb
        self.client = None
        self.snapshot = read_json(self.path)
        self.sid = identity(self.snapshot)
        if self.path.with_suffix('.sha256').read_text().strip() != self.sid:
            raise ValueError('Runtime checksum differs')
        rows = list(csv.DictReader((DATA / 'manifest.csv').read_text(encoding='utf-8-sig').splitlines()))
        self.rows = {r['image_id']: r for r in rows}
        if len(rows) != len(self.rows):
            raise ValueError('Duplicate manifest ID')
        d = self.snapshot
        if len(self.rows) != len(d['ids']) or set(self.rows) != set(d['ids']):
            raise ValueError('Manifest and runtime IDs differ')
        if len(d['ids']) != len(set(d['ids'])) or d['ids'] != [r['id'] for r in d['records']]:
            raise ValueError('Runtime IDs/records differ')
        if d['method'] != 'C70' or d['weights'] != [0.1, 0.1, 0.25, 0.05, 0.2, 0.3]:
            raise ValueError('Unsupported descriptor weights')
        if not np.allclose(d['kernel_weights'], [0.1, 0.6, 0.25, 0.05], atol=1e-15, rtol=0):
            raise ValueError('Unsupported packed kernel')
        for record in d['records']:
            row = self.rows[record['id']]
            if row['source_sha256'] != record['sha'] or row['mask_sha256'] != record['mask_sha256']:
                raise ValueError('Manifest provenance differs: ' + record['id'])
        self._asset_stamps = {}
        if mongodb:
            try:
                # scaler, vector đã chuẩn hóa và cây đọc từ pwh_body_indexes
                stored = self.db.pwh_body_indexes.find_one({'_id': self.sid})
                if stored is None or stored != self.index_document():
                    raise ValueError('MongoDB index missing/different; run init-db explicitly')
                snapshot = {**d, **{k: stored[k] for k in ('ids', 'scalers', 'blocks', 'tree')}}
                # đọc 6 vector của từng ảnh từ pwh_body_features
                rows = {f['image_id']: f['features'] for f in
                    self.db.pwh_body_features.find({'snapshot_id': self.sid})}
                if set(rows) != set(snapshot['ids']):
                    raise ValueError('MongoDB feature documents differ from snapshot IDs')
                snapshot['records'] = [{**r, 'features': rows[r['id']]} for r in snapshot['records']]
                self.snapshot = snapshot
            except Exception:
                self.close()
                raise

    @property
    def db(self):
        if self.client is None:
            from pymongo import MongoClient
            self.client = MongoClient(os.environ.get('MONGODB_URI', 'mongodb://127.0.0.1:27017/'),
                serverSelectionTimeoutMS=5000)
        return self.client[DATABASE]

    def check_database(self):
        if self.mongodb:
            if self.db.pwh_body_indexes.find_one({'_id': self.sid}, {'_id': 1}) is None:
                raise ValueError('MongoDB snapshot is no longer available')

    def asset(self, image_id, kind='image', verify=True):
        row = self.rows[image_id]
        path = (DATA / row[kind + '_path']).resolve()
        if not path.is_relative_to(DATA.resolve()):
            raise ValueError('Manifest path escapes data directory')
        if verify:
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if self._asset_stamps.get(path) != stamp:
                expected = row['source_sha256' if kind == 'image' else 'mask_sha256']
                if file_hash(path) != expected:
                    raise ValueError('Asset checksum differs: ' + image_id)
                self._asset_stamps[path] = stamp
        return path

    # Mở ảnh kho để hiển thị: bật MongoDB thì lấy từ collection images, không thì đọc file
    def open_image(self, image_id):
        if not self.mongodb:
            return Image.open(self.asset(image_id))
        document = self.db.images.find_one({'_id': image_id})
        if document is None:
            raise ValueError('MongoDB image missing: ' + image_id)
        data = bytes(document['image']['bytes'])
        if hashlib.sha256(data).hexdigest() != self.rows[image_id]['source_sha256']:
            raise ValueError('MongoDB image differs: ' + image_id)
        return Image.open(io.BytesIO(data))

    # Mask cuối (đã lấp lỗ), đúng mask đã dùng để trích đặc trưng
    def mask_document(self, record):
        with Image.open(self.asset(record['id'], 'mask')) as opened:
            mask = np.array(opened)
        if array_hash(mask) != record['mask_array_sha256']:
            with Image.open(self.asset(record['id'])) as opened:
                rgb = np.array(opened)
            mask, _ = imaging.resolve_mask(mask, rgb, self.snapshot['known_masks'])
            if mask is None or array_hash(mask) != record['mask_array_sha256']:
                raise ValueError('Reviewed final mask differs: ' + record['id'])
        buffer = io.BytesIO()
        Image.fromarray(mask).save(buffer, format='PNG')
        return {'bytes': buffer.getvalue(), 'mime': 'image/png'}

    def check_mask(self, image, record):
        if 'mask' not in image:
            return False
        with Image.open(io.BytesIO(bytes(image['mask']['bytes']))) as opened:
            return array_hash(np.array(opened)) == record['mask_array_sha256']

    # document chỉ mục: chỉ giữ phần dùng chung để tìm kiếm
    def index_document(self):
        d = self.snapshot
        return {'_id': self.sid, 'ids': d['ids'], 'scalers': d['scalers'], 'blocks': d['blocks'], 'tree': d['tree']}

    def verify_database(self):
        # đọc lại từ DB để kiểm tra đã lưu đúng
        d = self.snapshot
        stored = self.db.pwh_body_indexes.find_one({'_id': self.sid})
        if stored is None or stored != self.index_document():
            raise ValueError('MongoDB snapshot differs')
        count = self.db.pwh_body_features.count_documents({'snapshot_id': self.sid})
        if count != len(d['ids']):
            raise ValueError('MongoDB feature count differs')
        for r in d['records']:
            f = self.db.pwh_body_features.find_one({'_id': self.sid + ':' + r['id']})
            if f is None or f['features'] != r['features']:
                raise ValueError('MongoDB feature differs: ' + r['id'])
            image = self.db.images.find_one({'_id': r['id']})
            if image is None or hashlib.sha256(bytes(image['image']['bytes'])).hexdigest() != r['sha']:
                raise ValueError('MongoDB image differs: ' + r['id'])
            if not self.check_mask(image, r):
                raise ValueError('MongoDB mask missing/different, run init-db: ' + r['id'])
        return {'images': len(d['ids']), 'features': count, 'snapshot_id': self.sid, 'writes': 0}

    def initialize_database(self):
        # Lưu DB (lệnh init-db): chỉ thêm phần còn thiếu, không ghi đè
        from bson import Binary, BSON
        db, d = (self.db, self.snapshot)
        index = self.index_document()
        if len(BSON.encode(index)) >= 16 * 1024 * 1024:
            raise ValueError('Runtime exceeds MongoDB document size limit')
        documents = []
        new_masks = []
        for r in d['records']:
            path = self.asset(r['id'])
            image = db.images.find_one({'_id': r['id']})
            if image is not None:
                if hashlib.sha256(bytes(image['image']['bytes'])).hexdigest() != r['sha']:
                    raise ValueError('Existing MongoDB image conflicts: ' + r['id'])
                # DB cũ chưa có mask thì chỉ thêm trường mask
                if 'mask' not in image:
                    new_masks.append((r['id'], self.mask_document(r)))
                elif not self.check_mask(image, r):
                    raise ValueError('Existing MongoDB mask conflicts: ' + r['id'])
            else:
                with Image.open(path) as opened:
                    width, height = opened.size
                # ảnh gốc và mask
                documents.append((db.images, {'_id': r['id'], 'image': {'bytes': Binary(path.read_bytes()),
                    'filename': path.name, 'mime': 'image/jpeg', 'width': width, 'height': height},
                    'mask': self.mask_document(r)}))
            # đặc trưng của ảnh, nối với images qua image_id
            feature = {'_id': self.sid + ':' + r['id'], 'snapshot_id': self.sid, 'image_id': r['id'],
                'features': r['features']}
            documents.append((db.pwh_body_features, feature))
        documents.append((db.pwh_body_indexes, index))
        missing = []
        for collection, document in documents:
            existing = collection.find_one({'_id': document['_id']})
            if existing is None:
                missing.append((collection, document))
            elif existing != document:
                raise ValueError('Immutable document conflict: ' + document['_id'])
        for collection, document in missing:
            collection.insert_one(document)
        for image_id, mask in new_masks:
            db.images.update_one({'_id': image_id}, {'$set': {'mask': mask}})
        db.pwh_body_features.create_index([('snapshot_id', 1), ('image_id', 1)], unique=True)
        result = self.verify_database()
        result['writes'] = len(missing) + len(new_masks)
        return result

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

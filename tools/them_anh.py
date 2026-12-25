# Thêm 1 ảnh mới vào MongoDB: THEM đường_dẫn_ảnh      Xóa ảnh vừa thêm: THEM --xoa mã_ảnh
import io
import sys
from pathlib import Path
from PIL import Image

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / 'src'))
import features
import image_processing as im
from database import Repository

# ảnh thêm tay chưa nằm trong cây tìm kiếm nên để nhãn riêng, kho 500 ảnh không bị ảnh hưởng
CHO = 'them_tay'

def main():
    if len(sys.argv) < 2:
        sys.exit('Gõ: THEM đường_dẫn_ảnh   hoặc   THEM --xoa mã_ảnh')
    kho = Repository()
    db = kho.db
    try:
        if sys.argv[1] == '--xoa':
            ma = sys.argv[2]
            if db.pwh_body_features.delete_one({'_id': CHO + ':' + ma}).deleted_count == 0:
                sys.exit('Không có ảnh thêm tay mã: ' + ma)
            db.images.delete_one({'_id': ma})
            print('Đã xóa', ma)
            return
        anh = Path(sys.argv[1])
        if not anh.is_file():
            sys.exit('Không thấy file: ' + str(anh))
        ma = anh.stem
        if db.images.find_one({'_id': ma}, {'_id': 1}):
            sys.exit('Mã ảnh đã có trong CSDL: ' + ma)
        # bước 1: đưa về 300 x 400 và tách nền
        rgb, _, thong_tin = im.read_query(anh)
        mask = im.tach_nen_tu_viet(rgb, thong_tin['canvas'])
        # bước 2: trích 6 vector đặc trưng
        vector = {k: v.tolist() for k, v in features.extract(rgb, mask).items()}
        jpg, png = io.BytesIO(), io.BytesIO()
        Image.fromarray(rgb).save(jpg, format='JPEG', quality=95)
        Image.fromarray(mask).save(png, format='PNG')
        # bước 3: ghi vào 2 collection
        db.images.insert_one({'_id': ma, 'image': {'bytes': jpg.getvalue(), 'filename': anh.name,
            'mime': 'image/jpeg', 'width': rgb.shape[1], 'height': rgb.shape[0]},
            'mask': {'bytes': png.getvalue(), 'mime': 'image/png'}})
        db.pwh_body_features.insert_one({'_id': CHO + ':' + ma, 'snapshot_id': CHO, 'image_id': ma,
            'features': vector})
        print('Đã thêm', ma, 'vào images và pwh_body_features')
        for ten, v in vector.items():
            print('  ', ten, len(v), 'số')
    finally:
        kho.close()

main()

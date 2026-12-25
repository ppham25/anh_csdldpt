# Tách nền 1 ảnh bằng hàm tự viết rồi mở hình: ảnh gốc | mask | đã tách nền
# Gõ: TACH 03 (ảnh số 03 trong data/demo) hoặc TACH đường_dẫn_ảnh
import sys
from pathlib import Path
import numpy as np
from PIL import Image

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / 'src'))
import image_processing as im

ten = sys.argv[1] if len(sys.argv) > 1 else '03'
if Path(ten).is_file():
    anh = Path(ten)
else:
    tim = sorted((GOC / 'data' / 'demo').glob(ten.zfill(2) + '_*'))
    if not tim:
        sys.exit('Không thấy ảnh: ' + ten)
    anh = tim[0]

rgb, _, thong_tin = im.read_query(anh)
mask = im.tach_nen_tu_viet(rgb, thong_tin['canvas'])
tach = rgb.copy()
tach[mask == 0] = 255

hinh = Image.fromarray(np.hstack([rgb, np.dstack([mask] * 3), tach]))
(GOC / 'results').mkdir(exist_ok=True)
ra = GOC / 'results' / 'tach.png'
hinh.save(ra)
print('Ảnh:', anh.name, '| số pixel chai:', int((mask > 0).sum()), '| lưu ở', ra)
if '--khong-mo' not in sys.argv:
    hinh.show()

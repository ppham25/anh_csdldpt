# Tab "Xem và so 2 ảnh": xem ảnh, mask, 6 vector của 2 ảnh trong kho và khoảng cách giữa chúng
import io
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from PIL import Image, ImageTk
import features
from database import Repository

TEN_BO = {'global_color': 'HSV128 (màu cả chai)', 'regions': 'HSV384 (màu 3 dải)', 'shape': 'Shape9 (hình dạng)',
    'glcm': 'GLCM4 (kết cấu)', 'joint': 'PWH192 (màu bỏ phiếu)', 'body_conditional': 'C10 (màu thân)'}
DAI = ('trên', 'giữa', 'dưới')


def y_nghia(bo, i):
    # số thứ i của mỗi bộ là gì
    if bo == 'shape':
        return ('rộng / cao', 'độ lấp đầy hộp bao')[i] if i < 2 else f'moment Hu {i - 1} (lấy log)'
    if bo == 'glcm':
        return ('contrast (tương phản)', 'homogeneity (độ đồng đều)', 'energy (năng lượng)', 'correlation (tương quan)')[i]
    if bo == 'body_conditional':
        return f'sắc màu quanh {i * 60}°' if i < 6 else f'không màu, độ sáng {(i - 6) * 25}-{(i - 5) * 25}%'
    if bo == 'joint':
        dai, j = divmod(i, 64)
        r, g, b = (round((k + 0.5) / 4 * 255) for k in (j // 16, j // 4 % 4, j % 4))
        return f'dải {DAI[dai]}, gần màu RGB({r}, {g}, {b})'
    dai, j = divmod(i, 128)
    h, s, v = j // 16, j // 4 % 4, j % 4
    o_mau = f'H {h * 45}-{(h + 1) * 45}°, S {s * 25}-{(s + 1) * 25}%, V {v * 25}-{(v + 1) * 25}%'
    return f'dải {DAI[dai]}, {o_mau}' if bo == 'regions' else o_mau


def doc_anh(kho, image_id):
    # ảnh gốc, mask cuối, ảnh đã tách nền (pixel ngoài mask đổi thành trắng)
    with kho.open_image(image_id) as mo:
        rgb = np.array(mo.convert('RGB'))
    ban_ghi = next(r for r in kho.snapshot['records'] if r['id'] == image_id)
    if kho.mongodb:
        document = kho.db.images.find_one({'_id': image_id})
        if not kho.check_mask(document, ban_ghi):
            raise ValueError('MongoDB chưa có mask của ' + image_id + '; hãy chạy init-db')
        du_lieu = bytes(document['mask']['bytes'])
    else:
        du_lieu = kho.mask_document(ban_ghi)['bytes']
    with Image.open(io.BytesIO(du_lieu)) as mo:
        mask = np.array(mo)
    tach = rgb.copy()
    tach[mask == 0] = 255
    return rgb, mask, tach


def so_hai_anh(kho, a, b):
    # chuẩn hóa vector 2 ảnh rồi tính từng khoảng cách, giống lúc tìm kiếm
    ban_ghi = {r['id']: r for r in kho.snapshot['records']}
    tho = [{k: np.asarray(ban_ghi[i]['features'][k]) for k in features.KEYS} for i in (a, b)]
    chuan = [features.transform(x, kho.snapshot['scalers']) for x in tho]
    dong_gop = features.contributions(chuan[1], chuan[0])
    d = float(dong_gop.sum())
    return dict(tho=tho, chuan=chuan, dong_gop=dong_gop, D=d, S=1.0 / (1.0 + d))


class SoSanhTab:

    def __init__(self, tabs, mongo):
        self.mongo = mongo
        self.kho = None
        self.ket_qua = None
        khung = ttk.Frame(tabs)
        tabs.add(khung, text='Xem và so 2 ảnh')
        thanh = ttk.Frame(khung)
        thanh.pack(fill='x', pady=6)
        self.ma_a, self.ma_b = tk.StringVar(value='wine_0567'), tk.StringVar(value='wine_0563')
        self.o_chon = []
        for ten, bien in (('Ảnh A', self.ma_a), ('Ảnh B', self.ma_b)):
            ttk.Label(thanh, text=ten).pack(side='left', padx=5)
            o = ttk.Combobox(thanh, textvariable=bien, width=16)
            o.pack(side='left')
            self.o_chon.append(o)
        ttk.Button(thanh, text='Xem và so', command=self.xem).pack(side='left', padx=10)
        self.tong = tk.StringVar(value='Chọn hoặc gõ mã 2 ảnh trong kho.')
        ttk.Label(thanh, textvariable=self.tong).pack(side='left', padx=5)
        hang_anh = ttk.Frame(khung)
        hang_anh.pack()
        self.o_anh = []
        for cot in range(6):
            o = ttk.Label(hang_anh, text=('Ảnh gốc', 'Mask', 'Đã tách nền')[cot % 3], compound='bottom')
            o.grid(row=0, column=cot, padx=(24 if cot == 3 else 4, 4))
            self.o_anh.append(o)
        self.bang_d = self.tao_bang(khung, 7, (('Bộ đặc trưng', 260), ('Khoảng cách', 110),
            ('Đã chuẩn hóa', 130), ('Trọng số', 110), ('Góp vào D', 130)))
        dong = ttk.Frame(khung)
        dong.pack(fill='x', pady=(6, 2))
        ttk.Label(dong, text='Xem từng số của bộ:').pack(side='left', padx=5)
        self.bo = tk.StringVar(value=TEN_BO['shape'])
        chon_bo = ttk.Combobox(dong, textvariable=self.bo, state='readonly', width=28, values=list(TEN_BO.values()))
        chon_bo.pack(side='left')
        chon_bo.bind('<<ComboboxSelected>>', lambda _: self.hien_vector())
        self.bang_v = self.tao_bang(khung, 9, (('Thứ tự', 60), ('Ý nghĩa', 380), ('A thô', 120),
            ('A chuẩn hóa', 120), ('B thô', 120), ('B chuẩn hóa', 120)), gian=True)

    def tao_bang(self, cha, cao, cot, gian=False):
        khung = ttk.Frame(cha)
        khung.pack(fill='both' if gian else 'x', expand=gian)
        bang = ttk.Treeview(khung, columns=[c for c, _ in cot], show='headings', height=cao)
        for i, (ten, rong) in enumerate(cot):
            bang.heading(ten, text=ten)
            bang.column(ten, width=rong, anchor='w' if ten in ('Bộ đặc trưng', 'Ý nghĩa') else 'center')
        if gian:
            cuon = ttk.Scrollbar(khung, command=bang.yview)
            bang.configure(yscrollcommand=cuon.set)
            cuon.pack(side='right', fill='y')
        bang.pack(side='left', fill='both', expand=True)
        return bang

    def mo_kho(self):
        # đọc kho một lần, đổi nguồn (MongoDB hay file) thì đọc lại
        if self.kho is None or self.kho.mongodb != self.mongo.get():
            self.dong()
            self.tong.set('Đang đọc kho…')
            self.bang_d.update_idletasks()
            self.kho = Repository(mongodb=self.mongo.get())
            for o in self.o_chon:
                o.configure(values=sorted(self.kho.snapshot['ids']))
        return self.kho

    def xem(self):
        a, b = self.ma_a.get().strip(), self.ma_b.get().strip()
        try:
            kho = self.mo_kho()
            for ma in (a, b):
                if ma not in kho.snapshot['ids']:
                    raise ValueError('Không có ảnh này trong kho: ' + ma)
            anh = doc_anh(kho, a) + doc_anh(kho, b)
            self.ket_qua = so_hai_anh(kho, a, b)
        except Exception as loi:
            self.tong.set('Chưa so được')
            messagebox.showerror('Xem và so 2 ảnh', str(loi))
            return
        self.hinh = [ImageTk.PhotoImage(Image.fromarray(x).resize((150, 200))) for x in anh]
        for o, hinh in zip(self.o_anh, self.hinh):
            o.configure(image=hinh)
        kq = self.ket_qua
        self.bang_d.delete(*self.bang_d.get_children())
        for bo, w, g in zip(features.KEYS, features.WEIGHTS, kq['dong_gop']):
            self.bang_d.insert('', 'end', values=(TEN_BO[bo], 'L2' if bo in ('shape', 'glcm') else 'L1',
                f'{g / w:.4f}', f'{w:.2f}', f'{g:.4f}'))
        self.bang_d.insert('', 'end', values=('Tổng D', '', '', '1.00', f"{kq['D']:.4f}"))
        nguon = 'MongoDB' if kho.mongodb else 'file'
        self.tong.set(f"D = {kq['D']:.4f} (nhỏ là giống)   S = 1/(1+D) = {kq['S']:.4f}   Đọc từ {nguon}")
        self.hien_vector()

    def hien_vector(self):
        self.bang_v.delete(*self.bang_v.get_children())
        if self.ket_qua is None:
            return
        bo = next(k for k, ten in TEN_BO.items() if ten == self.bo.get())
        cot = [v[bo] for cap in zip(self.ket_qua['tho'], self.ket_qua['chuan']) for v in cap]
        for i, so in enumerate(zip(*cot)):
            self.bang_v.insert('', 'end', values=(i, y_nghia(bo, i), *(f'{x:.4f}' for x in so)))

    def dong(self):
        if self.kho is not None:
            self.kho.close()
            self.kho = None

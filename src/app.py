"""Tìm kiếm ảnh chai rượu - nhóm 11 (giao diện và các lệnh chạy)."""
import json
import os
import shutil
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from PIL import Image, ImageTk
import sys
from worker import Client, request_arguments
from so_sanh import SoSanhTab
ROOT = Path(__file__).resolve().parents[1]

def create_root():
    # máy nào không tìm thấy Tcl/Tk thì chép từ thư mục cài Python
    try:
        return tk.Tk()
    except tk.TclError as error:
        if 'init.tcl' not in str(error):
            raise
        source = Path(sys.base_prefix) / 'tcl'
        local = ROOT / '.cache/tk_runtime'
        for name, variable in (('tcl8.6', 'TCL_LIBRARY'), ('tk8.6', 'TK_LIBRARY')):
            folder = source / name
            if not folder.is_dir():
                raise RuntimeError('Thiếu Tcl/Tk; cần bật Tcl/Tk trong bộ cài Python.') from error
            target = local / name
            if not target.exists():
                shutil.copytree(folder, target)
            os.environ[variable] = str(target.resolve())
        return tk.Tk()

class App:

    def __init__(self, root):
        self.root = root
        root.title('BTL nhóm 11 · C100-C70 / C70 / MongoDB / VP-tree')
        root.geometry('1320x900')
        self.image = None
        self.mask = None
        self.process = None
        self.events = queue.Queue()
        self.photo = None
        self.backend = Client()
        self.closed = False
        bar = ttk.Frame(root)
        bar.pack(fill='x', padx=12, pady=10)
        ttk.Button(bar, text='1. Chọn ảnh mới', command=self.choose_image).pack(side='left', padx=5)
        ttk.Button(bar, text='2. Mask có sẵn (tùy chọn)', command=self.choose_mask).pack(side='left', padx=5)
        ttk.Button(bar, text='Bỏ mask (tự tách nền)', command=self.clear_mask).pack(side='left', padx=5)
        self.segmentation = tk.StringVar(value='Tách nền: tự viết')
        ttk.Combobox(bar, textvariable=self.segmentation, state='readonly', width=18,
            values=['Tách nền: tự viết', 'Tách nền: BiRefNet']).pack(side='left', padx=5)
        self.mongo = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='Đọc snapshot từ MongoDB', variable=self.mongo).pack(side='left', padx=5)
        default = 'C70'
        self.method = tk.StringVar(value=default)
        self.method_box = ttk.Combobox(bar, textvariable=self.method, state='readonly',
            width=23, values=['C70', 'C100-C70'])
        self.method_box.pack(side='left', padx=5)
        self.button = ttk.Button(bar, text='3. Tìm Top-5', command=self.start)
        self.button.pack(side='left', padx=5)
        self.status = tk.StringVar(value='Chọn ảnh; mask phải cùng kích thước ảnh sau EXIF. Kết quả xếp theo độ tương đồng S = 1/(1+D) giảm dần (D là khoảng cách C70).')
        ttk.Label(root, textvariable=self.status, wraplength=1150).pack(fill='x', padx=12)
        tabs = ttk.Notebook(root)
        tabs.pack(fill='both', expand=True, padx=12, pady=10)
        top = ttk.Frame(tabs)
        tabs.add(top, text='Top-5')
        self.preview = ttk.Label(top)
        self.preview.pack()
        detail = ttk.Frame(tabs)
        tabs.add(detail, text='Giá trị trung gian và provenance')
        self.text = tk.Text(detail, wrap='word')
        self.text.pack(fill='both', expand=True)
        self.so_sanh = SoSanhTab(tabs, self.mongo)
        ttk.Button(root, text='Mở kết quả JSON đã lưu', command=self.saved).pack(pady=5)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(150, self.poll)

    def choose_image(self):
        p = filedialog.askopenfilename(initialdir=ROOT / 'data/demo', filetypes=[('Ảnh', '*.jpg *.jpeg *.png *.webp *.bmp')])
        if p:
            self.image = Path(p)
            self.mask = None
            self.status.set(str(self.image))

    def choose_mask(self):
        p = filedialog.askopenfilename(filetypes=[('Mask nhị phân', '*.png')])
        if p:
            self.mask = Path(p)
            self.status.set('Mask: ' + p)

    def clear_mask(self):
        self.mask = None
        self.status.set('Không dùng mask có sẵn: hệ thống tự tách nền theo lựa chọn ở ô "Tách nền".')

    def start(self):
        if self.process is not None:
            return
        if self.image is None:
            messagebox.showinfo('Ảnh', 'Cần chọn ảnh truy vấn.')
            return
        output = ROOT / 'results' / 'queries' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        command = [sys.executable, '-B', str(Path(__file__)), 'search', '--image', str(self.image),
            '--output', str(output)]
        if self.method.get().startswith('C100'):
            command += ['--cascade']
        if self.mask:
            command += ['--mask', str(self.mask)]
        command += ['--segmentation', 'birefnet' if 'BiRefNet' in self.segmentation.get() else 'tu_viet']
        if self.mongo.get():
            command += ['--mongodb']
        self.launch(command, output)

    def launch(self, command, output):
        self.button.configure(state='disabled')
        self.method_box.configure(state='disabled')
        self.process = 'starting'
        self.status.set('Đang trích đặc trưng và tìm bằng VP-tree…')
        threading.Thread(target=self.worker, args=(command, output), daemon=True).start()

    def worker(self, command, output):
        try:
            self.process = 'session'
            self.backend.request(request_arguments(command[3:]))
            result = output / 'results.json'
            state = json.loads(result.read_text(encoding='utf-8')).get('state')
            if not self.closed:
                self.events.put(('review' if state == 'needs_mask_review' else 'ok', result))
        except Exception as e:
            if not self.closed:
                self.events.put(('error', str(e)))

    def poll(self):
        try:
            kind, data = self.events.get_nowait()
            self.process = None
            self.button.configure(state='normal')
            self.method_box.configure(state='readonly')
            if kind == 'review':
                self.review_mask(data)
            elif kind == 'ok':
                self.show(data)
            else:
                self.status.set('Truy vấn chưa hoàn tất')
                messagebox.showerror('Lỗi', data)
        except queue.Empty:
            pass
        self.root.after(150, self.poll)

    def review_mask(self, p):
        win = tk.Toplevel(self.root)
        win.withdraw()
        win.title('Kiểm tra vùng rỗng trong mask chai')
        win.transient(self.root)
        self.review_window = win
        ttk.Label(win, text='Vùng đỏ có thể là lòng chai bị bỏ sót hoặc lỗ thật của quai/nắp.\nChọn lấp nếu đó là phần chai; giữ mask gốc nếu đó là lỗ thật. Có thể hủy để dùng mask khác.',
            wraplength=940).pack(padx=10, pady=10)
        im = Image.open(Path(p).parent / 'mask_review.jpg')
        im.thumbnail((960, 430))
        self.review_photo = ImageTk.PhotoImage(im)
        ttk.Label(win, image=self.review_photo).pack(padx=10)
        bar = ttk.Frame(win)
        bar.pack(pady=12)
        for title, choice in [('Giữ mask gốc', 'keep'), ('Lấp vùng rỗng', 'fill')]:
            ttk.Button(bar, text=title, command=lambda c=choice: self.resume_mask_choice(p,
                c)).pack(side='left', padx=8)

        def cancel():
            win.destroy()
            self.status.set('Đã hủy truy vấn; có thể chọn mask khác và tìm lại.')
        ttk.Button(bar, text='Hủy', command=cancel).pack(side='left', padx=8)
        win.protocol('WM_DELETE_WINDOW', cancel)
        self.status.set('Cần kiểm tra mask trước khi xếp hạng; ảnh và mask đã lưu, không phải tách nền lại.')
        if self.root.state() != 'withdrawn':
            win.deiconify()
            win.grab_set()

    def resume_mask_choice(self, p, choice):
        if getattr(self, 'review_window', None) is not None:
            self.review_window.destroy()
            self.review_window = None
        output = Path(p).parent
        command = [sys.executable, '-B', str(Path(__file__)), 'search', '--prepared', str(output),
            '--mask-choice', choice, '--output', str(output)]
        if json.loads(Path(p).read_text(encoding='utf-8')).get('method') == 'C100-C70':
            command += ['--cascade']
        if self.mongo.get():
            command += ['--mongodb']
        self.launch(command, output)

    def show(self, p):
        r = json.loads(Path(p).read_text(encoding='utf-8'))
        if r.get('state') != 'success' or len(r.get('top5', [])) != 5:
            raise ValueError('Invalid PWH result')
        im = Image.open(Path(p).parent / 'top5.jpg')
        im.thumbnail((1060, 660))
        self.photo = ImageTk.PhotoImage(im)
        self.preview.configure(image=self.photo)
        self.text.delete('1.0', 'end')
        self.text.insert('end', json.dumps(r, ensure_ascii=False, indent=2))
        total = r.get('processing_until_result_export_seconds', r.get('prepare_and_search_seconds'))
        mask_seconds = r.get('timings', {}).get('mask_and_model_seconds')
        elapsed = f' · Tổng xử lý {total:.1f} s' if total is not None else ''
        if r.get('acceleration', {}).get('mask_cache_hit'):
            elapsed += ' · Dùng lại mask đã tính'
        elif mask_seconds is not None:
            elapsed += f' · Tạo mask {mask_seconds:.1f} s'
        self.status.set(f"{r.get('method', 'PWH v1')} · {r['source']}{elapsed} · {r['search_seconds'] * 1000:.2f} ms tìm cây · {r['distance_calls']} phép tính · {p}")

    def saved(self):
        p = filedialog.askopenfilename(initialdir=ROOT / 'results', filetypes=[('Kết quả', 'results.json')])
        if p:
            try:
                self.show(p)
            except Exception as e:
                messagebox.showerror('Kết quả', str(e))

    def close(self):
        self.closed = True
        self.so_sanh.dong()
        self.backend.close()
        self.root.destroy()

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    commands.add_parser('gui', help='Mở giao diện desktop')
    query = commands.add_parser('search', help='Tìm Top-5 và lưu kết quả')
    query.add_argument('--image')
    query.add_argument('--mask')
    query.add_argument('--output', required=True)
    query.add_argument('--prepared')
    query.add_argument('--mask-choice', choices=['keep', 'fill'])
    query.add_argument('--cascade', action='store_true')
    query.add_argument('--mongodb', action='store_true')
    query.add_argument('--segmentation', choices=['tu_viet', 'birefnet'], default='tu_viet',
        help='Cách tạo mask khi không cung cấp mask: tu_viet (mặc định, nhóm tự cài đặt) hoặc birefnet')
    query.add_argument('--runtime', help='Snapshot JSON khác; mặc định data/runtime.json')
    check = commands.add_parser('check', help='Kiểm tra ảnh, mask, runtime và cây')
    check.add_argument('--mongodb', action='store_true')
    check.add_argument('--full', action='store_true', help='Trích lại 500 ảnh và fit lại scaler')
    check.add_argument('--output', default=str(ROOT / 'results/verification.json'))
    commands.add_parser('init-db', help='Nhập các document còn thiếu vào MongoDB; không ghi đè')
    build = commands.add_parser('build', help='Trích toàn kho và dựng snapshot vào thư mục mới')
    build.add_argument('--output', required=True)
    evaluation = commands.add_parser('evaluate', help='Tính lại P@5 từ nhãn gốc')
    evaluation.add_argument('--output', default=str(ROOT / 'results/evaluation.json'))
    packing = commands.add_parser('package', help='Đóng gói dự án để nộp')
    packing.add_argument('--output', default=str(ROOT / 'dist/Nhom_11_CSDLDPT.zip'))
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command in (None, 'gui'):
        root = create_root()
        App(root)
        root.mainloop()
        return
    if command == 'search':
        from search import SearchEngine
        engine = SearchEngine(mongodb=args.pop('mongodb'), runtime=args.pop('runtime'))
        try:
            result = engine.search(**args)
            result = {k: result[k] for k in ('state', 'method', 'runtime_id')}
        finally:
            engine.close()
    elif command == 'init-db':
        from database import Repository
        repository = Repository()
        try:
            result = repository.initialize_database()
        finally:
            repository.close()
    else:
        import manage
        operation = {'check': manage.verify, 'build': manage.rebuild, 'evaluate': manage.evaluate,
            'package': manage.package}[command]
        result = operation(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        sys.exit(1)

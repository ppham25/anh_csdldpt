# Hệ CSDL và tìm kiếm ảnh chai rượu — Nhóm 11

Dự án quản trị 500 ảnh chai rượu và sáu bộ đặc trưng trong MongoDB, nhận ảnh truy vấn và trả năm ảnh gần nhất theo nội dung. Giao diện desktop dùng Tkinter. C70 là phương án mặc định; C100-C70 là đối chứng lọc 100 ứng viên theo màu rồi xếp lại bằng C70.

## Tài liệu và gói nộp

- [Báo cáo Câu 3–4](docs/BAO_CAO_CAU_3_4_NHOM_11_NOP.docx), [bản PDF](docs/BAO_CAO_CAU_3_4_NHOM_11_NOP.pdf).
- [Báo cáo Câu 1–2](docs/BAO_CAO_CAU_1_2_NHOM_11.docx).
- [Đề Câu 3–4](docs/DE_BAI_CAU_3_4.md), [hướng dẫn nộp và demo](docs/HUONG_DAN_NOP_BAI.md).
- [Tài liệu bảo vệ](docs/TAI_LIEU_BAO_VE.md): code nào, ở đâu, định nghĩa đặc trưng, code chạy thế nào.
- Có thể tự tạo ZIP nộp bài bằng lệnh `CHAY_DEMO.cmd package --output dist/Nhom_11_CSDLDPT_NOP.zip`. Thư mục `dist/` bị loại khỏi Git; ZIP là file tạo cục bộ.

## Cấu trúc

```text
src/
  app.py               Giao diện và lệnh chạy
  so_sanh.py           Tab "Xem và so 2 ảnh": ảnh đã tách nền, 6 vector, khoảng cách từng bộ
  worker.py            Tiến trình nền dùng lại trong một phiên
  tu_cai_dat.py        Thuật toán nhóm tự viết: RGB→HSV, histogram, moment Hu, hộp bao, loang BFS, L1/L2
  image_processing.py  Chuẩn hóa ảnh, tách nền tự viết (mặc định) hoặc BiRefNet, mask và lỗ kín
  features.py          Sáu bộ đặc trưng, scaler và đóng góp khoảng cách
  search.py            C70, VP-tree, đối chứng C100-C70 và xuất Top-5
  database.py          Manifest, checksum và khởi tạo/kiểm tra MongoDB
  manage.py            Xây kho, kiểm chứng, đánh giá và đóng gói
data/
  images/              500 ảnh JPEG RGB 300 × 400
  masks/               500 mask nguồn nhị phân, cùng ID với ảnh
  manifest.csv         Ánh xạ ID sang file ảnh/mask và SHA-256
  runtime.json         Vector thô, scaler, vector đóng gói, cây và cấu hình
  runtime.sha256       Mã nội dung snapshot C70
  mask_review.json     Bản đối chiếu quyết định rà lỗ trong runtime
  provenance.json      Danh mục và hồ sơ phân đoạn gốc
  models/              Thông tin/checksum BiRefNet; tải file ONNX riêng (tùy chọn)
  demo/                20 ảnh chép từ kho, tách nền tự viết ra mask sạch, dùng để demo
  examples/            14 ảnh mẫu, mask và kết quả tham chiếu
  evaluation/          Nhãn chấm, protocol và hồ sơ các vòng phát triển
    submission/        Minh chứng MongoDB, benchmark, GUI và kiểm thử bản nộp
docs/                  Báo cáo và tài liệu gốc
tests/                 Kiểm thử và kết quả tham chiếu
tools/
  verify_submission.py Thu lại minh chứng và đo thời gian trên máy chạy
  so_sanh_tu_cai_dat.py So hàm tự viết với OpenCV trên 500 ảnh (chỉ để kiểm chứng)
CHAY_DEMO.cmd          Điểm chạy Windows
requirements.txt       Các phiên bản thư viện đã dùng
```

`results/` chứa kết quả mới; `dist/` chứa ZIP. `archive/`, `_cleanup_work/`, `.cache/` và môi trường ảo là dữ liệu làm việc cục bộ, được loại khỏi ZIP. Mã trong `src/` chạy độc lập với các thư mục này.

## Cài đặt và khởi chạy

Môi trường đã kiểm tra: Windows 11, Python 3.13.16 có Tcl/Tk và MongoDB. Phiên bản thư viện nằm trong `requirements.txt`; cấu hình máy thực tế nằm trong [environment.json](data/evaluation/submission/environment.json).

Chạy từ thư mục gốc dự án:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Khởi động MongoDB, hoặc container MongoDB có cổng `27017` được ánh xạ ra máy. Mặc định ứng dụng kết nối `mongodb://127.0.0.1:27017/`. Nếu dùng địa chỉ khác, đặt biến `MONGODB_URI`.

```powershell
.\CHAY_DEMO.cmd init-db
.\CHAY_DEMO.cmd check --mongodb
.\CHAY_DEMO.cmd
```

`init-db` thêm document còn thiếu (và trường mask nếu CSDL cũ chưa có), từ chối nội dung xung đột và không ghi đè dữ liệu đã có. Không cần file SQL: ba collection là `wine_cbir_trial.images`, `pwh_body_features`, `pwh_body_indexes`; ảnh, mask và snapshot kèm dự án đủ để khôi phục chúng. Khi bật MongoDB, ảnh Top-5 được đọc từ collection `images`. Các lệnh kiểm tra và truy vấn không ghi MongoDB.

Trên máy phát triển, `CHAY_DEMO.cmd` ưu tiên `.venv-rembg`; trên máy khác dùng `.venv`. Không sao chép môi trường ảo từ máy cũ.

Tab "Xem và so 2 ảnh" nhận mã hai ảnh trong kho, hiện ảnh gốc, mask, ảnh đã tách nền, vector thô, vector đã chuẩn hóa và phần góp của từng bộ vào D. Tab này chỉ đọc dữ liệu.

Trong giao diện, chọn ảnh rồi tìm Top-5. Mask là tùy chọn. Nếu bỏ trống mask, mặc định ứng dụng tự tách nền bằng thuật toán nhóm tự viết (màu nền viền ảnh, ngưỡng Otsu, phép đóng, vùng liên thông lớn nhất), hợp với ảnh nền trơn (trắng hoặc có màu). Chọn "Tách nền: BiRefNet" (hoặc `--segmentation birefnet`) để dùng `data/models/birefnet-general.onnx` trên CPU; ảnh mới có thể mất hàng chục giây hoặc lâu hơn tùy máy. Model không được lưu trong Git và ứng dụng không tự tải model. Muốn tự tạo mask, tải model theo mục bên dưới. Nếu không có model, vẫn có thể tìm kiếm khi cung cấp mask PNG hợp lệ.

### Tải model BiRefNet (tùy chọn)

Model ONNX có dung lượng khoảng 928 MB nên không được đưa lên GitHub cùng mã nguồn. Chỉ cần tải model nếu muốn ứng dụng tự phân đoạn ảnh truy vấn khi bạn không chọn mask. Từ thư mục gốc dự án, chạy PowerShell:

```powershell
Invoke-WebRequest `
  -Uri "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx" `
  -OutFile "data/models/birefnet-general.onnx"
```

Sau khi tải, kiểm tra SHA-256:

```powershell
(Get-FileHash "data/models/birefnet-general.onnx" -Algorithm SHA256).Hash.ToLowerInvariant()
```

Giá trị phải trùng với trường `sha256` trong [`data/models/model_info.json`](data/models/model_info.json). Nếu khác, tải lại model trước khi sử dụng. Nguồn tải: [bản ONNX BiRefNet-general do dự án rembg phát hành](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx).

Mask cung cấp sẵn phải là PNG mode L, chỉ chứa 0 và 255, khớp kích thước ảnh sau khi chỉnh EXIF. Có thể bỏ chọn MongoDB để dùng snapshot cục bộ; khi đã chọn MongoDB, lỗi kết nối được báo trực tiếp.

## Tái lập kết quả

```powershell
# Mỗi truy vấn cần một thư mục output mới
.\CHAY_DEMO.cmd search --mongodb --image data/examples/demo_champagne/image.png --mask data/examples/demo_champagne/mask.png --output results/truy_van_1

# Trích lại toàn kho, fit lại scaler và kiểm tra 500 truy vấn cây/quét
.\CHAY_DEMO.cmd check --mongodb --full

# Tính lại P@5 bằng nhãn đã có; không tự sinh nhãn
.\CHAY_DEMO.cmd evaluate

# Dựng snapshot mới, giữ nguyên snapshot mặc định và MongoDB
.\CHAY_DEMO.cmd build --output results/snapshot_tai_lap

# Bật đủ 20 ca, gồm giao diện và suy luận CPU thật
$env:RUN_GUI_TESTS="1"
$env:RUN_MODEL_TESTS="1"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_system.py -v

# Thu lại benchmark, kết quả GUI không cung cấp mask và minh chứng CSDL
# Cần Windows có phiên desktop; output phải chưa chứa kết quả cũ
.\.venv\Scripts\python.exe -B tools/verify_submission.py --output results/minh_chung_moi

# Chọn tên ZIP chưa tồn tại nếu đã đóng gói trước đó
.\CHAY_DEMO.cmd package --output dist/Nhom_11_CSDLDPT_NOP.zip
```

Thêm `--cascade` vào lệnh `search` để chạy C100-C70. Snapshot dựng mới dùng với `search --runtime results/snapshot_tai_lap/runtime.json` ở chế độ cục bộ. Mỗi truy vấn xuất `results.json`, `query_features.json`, ảnh làm việc, mask trước/sau, overlay và ảnh Top-5.

## Đặc trưng và cách xếp hạng

| Bộ đặc trưng | Số chiều | Khoảng cách | Trọng số C70 |
|---|---:|---|---:|
| HSV toàn vùng chai | 128 | L1 | 0,10 |
| HSV theo ba dải bbox | 384 | L1 | 0,10 |
| Tỷ lệ cạnh, extent, Hu-log | 9 | L2 sau z-score | 0,25 |
| GLCM | 4 | L2 sau z-score | 0,05 |
| RGB mềm theo ba dải | 192 | L1 | 0,20 |
| Màu thân có điều kiện C10 | 10 | L1 | 0,30 |

Tổng 727 giá trị thô. Khoảng cách mỗi bộ được chia trung vị khoảng cách dương giữa các cặp ảnh kho. Scaler chỉ fit trên kho. D nhỏ hơn nghĩa là gần hơn; D không phải phần trăm giống nhau. C70 trả Top-5 trên toàn kho hợp lệ, loại SHA-256 file nguồn trùng và phá hòa theo ID. Mỗi truy vấn được đối chiếu bằng quét toàn bộ.

C100-C70 lấy chính xác 100 ứng viên gần nhất theo nhóm màu rồi tìm Top-5 C70 trong tập đó; không bảo đảm trùng Top-5 C70 trên toàn kho. Cache chỉ giữ tối đa 8 mask và 8 bộ vector trong RAM; không lưu sẵn Top-5.

Snapshot mặc định: `c9cadbd5e84c6abfebab74f4d31abdb033b26003524abd1243125df9ce22f423`. Các đường dẫn lịch sử trong `record.source` và hồ sơ gốc được giữ để bảo toàn định danh và truy vết. Ứng dụng tra file hiện tại qua `data/manifest.csv`, không cần thư mục lịch sử tồn tại.

## Kết quả và giới hạn

- Kiểm tra MongoDB và trích lại 500 ảnh, fit lại scaler, đối chiếu 500 truy vấn: [full_verification.json](data/evaluation/submission/full_verification.json).
- Đủ 20/20 kiểm thử khi bật hai biến môi trường nêu trên: [tests.log](data/evaluation/submission/tests.log). Hồ sơ 210/46 ca trong `data/evaluation/performance/verification.json` thuộc bản mã lịch sử.
- C70 có P@5 trung bình 0,90 trên tám truy vấn phát triển và 1,00 trên bốn truy vấn demo bổ sung. C100-C70 tương ứng 0,925 và 1,00. [Điểm tái tính](data/evaluation/submission/quality_scores.json).
- [Benchmark bản nộp](data/evaluation/submission/benchmark.json) phân biệt tìm kiếm trong RAM, yêu cầu có mask, suy luận CPU và cache. [Ảnh giao diện truy vấn không có mask](data/evaluation/submission/gui_automatic_champagne.png).

P@5 dựa trên một người chấm và các truy vấn đã dùng khi phát triển/demo; đây không phải tập kiểm thử chất lượng độc lập. Một kết quả đạt khi cả điểm màu và dáng từ 0,5 trở lên. Không suy rộng số liệu này thành độ chính xác chung cho mọi ảnh mới.

Kho ảnh còn nền phức tạp, tay, che khuất, ảnh có chai khác trong nền và nền nhìn xuyên kính. Mask chọn chủ thể không chứng minh 500 ảnh đều đạt mọi yêu cầu bố cục; [nhận xét rà dữ liệu](data/evaluation/dataset_review.json) ghi rõ phạm vi kiểm tra. Chưa có mask chuẩn thủ công cho toàn kho để đo độ chính xác phân đoạn.

## Đề bài gốc được lưu lại

đề:( khong được phép xóa): "Xây dựng hệ CSDL lưu trữ và tìm kiếm ảnh chai rượu.
1.Hãy xây dựng/sưu tầm một bộ dữ liệu ảnh gồm ít nhất 500 files ảnh về các chai rượu. Các ảnh được lưu trữ với cùng kích thước, mỗi ảnh gồm 1 chai rượu nằm giữa ảnh. Các chai rượu được chụp ngang. Vật trong ảnh có tỉ lệ khung hình tương đồng nhau giữa các ảnh (Sinh viên tùy chọn định dạng ảnh). Hãy mô tả đặc điểm giống và khác nhau của các chai rượu trong các ảnh thu thập được.
2.Hãy xây dựng một hoặc vài bộ đặc trưng để nhận diện các chai rượu từ bộ dữ liệu đã thu thập. Các bộ thuộc tính phải bao gồm các đặc trưng giúp tìm sự tương đồng và tìm sự khác biệt giữa các chai rượu trong các ảnh. Hãy trình bày cụ thể về từng loại đặc trưng này cùng giá trị thông tin của các đặc trưng được sử dụng. 3. Triển khai các thuật toán/công cụ trích rút các đặc trưng đã được xác định trong bước 2. Hãy xây dựng hệ CSDL để quản trị các đặc trưng của tất cả ảnh đã có. 4. Triển khai hệ thống tìm kiếm ảnh tương đồng với đầu vào là một ảnh mới về một chai rượu nào đó, đầu ra là 5 ảnh giống nhất, xếp thứ tự giảm dần về độ tương đồng nội dung với ảnh đầu vào.
a.Trình bày sơ đồ khối của hệ thống, chức năng của từng khối/module của hệ thống cùng các dữ liệu vào/ra cho từng khối. Mô tả quy trình thực hiện yêu cầu của đề bài.
b. Hãy minh họa các kết quả trung gian (các giá trị đặc trưng, tính toán độ tương đồng) của quá trình truy vấn ảnh.
c. Đánh giá các kết quả đã đạt được.
5.Demo hệ thống."

# Nộp bài và demo Câu 3–4 — Nhóm 11

Gói hoàn thiện là `dist/Nhom_11_CSDLDPT_NOP.zip`. Sau giải nén, thư mục `Nhom_11/` chứa báo cáo, mã, dữ liệu, model, hướng dẫn và minh chứng. File V4 gốc trong Downloads được giữ nguyên; báo cáo đã sửa nằm tại `docs/BAO_CAO_CAU_3_4_NHOM_11_NOP.docx` và bản PDF cùng tên.

## Thành phần nộp

| Thành phần                                      | Vị trí                                           |
| ----------------------------------------------- | ------------------------------------------------ |
| Báo cáo Câu 3–4                                 | `docs/BAO_CAO_CAU_3_4_NHOM_11_NOP.docx`, `.pdf`  |
| Báo cáo Câu 1–2 để đối chiếu                    | `docs/BAO_CAO_CAU_1_2_NHOM_11.docx`              |
| Mã trích đặc trưng, CSDL, tìm kiếm, giao diện   | Toàn bộ `src/`                                   |
| 500 ảnh, mask, vector, scaler, chỉ mục và model | Toàn bộ `data/`                                  |
| Phiếu chấm và kết quả tái lập                   | `data/evaluation/`, đặc biệt `submission/`       |
| Kiểm thử và mã thu minh chứng                   | `tests/`, `tools/verify_submission.py`           |
| Cài đặt và khởi chạy                            | `README.md`, `requirements.txt`, `CHAY_DEMO.cmd` |

Đề không ấn định tên ZIP hoặc yêu cầu video/slide. Gói này là phương án nộp đầy đủ sản phẩm triển khai. Nếu hệ thống nhận bài yêu cầu tải báo cáo riêng, dùng PDF/Word cùng phiên bản trong ZIP. Model ONNX gần 973 MB làm gói nộp lớn; có thể gửi liên kết tải nếu cổng nộp giới hạn dung lượng và thầy cho phép.

## Dựng CSDL trên máy khác

Cài Python 3.13 có Tcl/Tk, tạo `.venv`, cài `requirements.txt` và khởi động MongoDB tại `mongodb://127.0.0.1:27017/`. Với Docker, cổng container MongoDB cần được ánh xạ ra cổng 27017 của máy.

```powershell
.\CHAY_DEMO.cmd init-db
.\CHAY_DEMO.cmd check --mongodb --full
.\CHAY_DEMO.cmd
```

Không cần file `.sql`. `init-db` dựng lại ba collection từ ảnh và snapshot kèm theo, chỉ thêm document thiếu và từ chối xung đột. Các lệnh kiểm tra và truy vấn không ghi MongoDB. Nếu kết nối khác mặc định, đặt `MONGODB_URI` trước khi chạy.

## Trình tự demo

1. Cho xem MongoDB: 500 ảnh và 500 bản ghi của snapshot C70 đang chọn. CSDL có thể chứa nhiều snapshot nên tổng số document đặc trưng có thể lớn hơn 500.
2. Mở giao diện, giữ tùy chọn MongoDB, chọn C70 và chọn ảnh chai nền trơn ngoài kho (ví dụ `data/examples/demo_champagne/image.png`). Chạy một lần kèm mask có sẵn để ra đúng kết quả trong báo cáo, rồi chạy lại bỏ trống mask với "Tách nền: tự viết" để minh họa bộ tách nền nhóm tự cài đặt (khoảng 1 giây). BiRefNet chỉ là tùy chọn.
3. Nếu có lỗ kín chưa được rà, xem vùng được đánh dấu và quyết định giữ/lấp dựa vào ảnh. Chờ đủ năm kết quả.
4. Giải thích D nhỏ hơn là gần hơn. Mở tab giá trị trung gian, chỉ ra sáu bộ đặc trưng, đóng góp và tổng khoảng cách.
5. Mở ca `add_031` để giải thích một trường hợp kết quả chưa tốt về màu dù gần về dáng. Phân biệt tính đúng của tìm kiếm theo metric với chất lượng thị giác do người chấm đánh giá.

Ảnh `demo_champagne` ngoài kho thích hợp để minh họa phép tính đã đối chiếu. Đây là ảnh phát triển/demo, không được giới thiệu là ảnh kiểm thử độc lập chưa từng sử dụng.

## Các sửa đổi đã thực hiện

- Báo cáo dùng cấu trúc `src/` và `data/`; cập nhật sơ đồ và cách tra ảnh qua `data/manifest.csv`.
- Thay các ghi chú biên tập bằng minh chứng MongoDB, giao diện, chuẩn hóa từng chiều và phiếu chấm gốc.
- Đo lại thời gian cùng cấu hình máy, giữ log gốc của bản nộp; phân biệt thời gian tìm kiếm, toàn yêu cầu, suy luận và cache.
- Báo cáo số kiểm thử hiện tại riêng với hồ sơ 210/46 ca của bản mã lịch sử.
- Giữ nguyên trọng số C70, snapshot, kho ảnh và nhãn chất lượng. Không tự chấm thêm hoặc gán P@5 cho ảnh thiếu nhãn.
- Thu gọn README, lưu nguyên đề gốc; bản README trước khi sửa nằm trong thư mục lưu trữ cục bộ và không phải phụ thuộc của gói nộp.

Các giới hạn về dữ liệu, một người chấm, tập truy vấn nhỏ đã dùng khi phát triển và thiếu tập kiểm thử độc lập vẫn được trình bày rõ trong báo cáo.

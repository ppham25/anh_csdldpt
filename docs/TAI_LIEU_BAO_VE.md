# Tài liệu bảo vệ — Nhóm 11

Tài liệu này trả lời các câu thầy hỏi: **code nào, dạng nào, ở đâu, định nghĩa đặc trưng, code chạy thế nào**. Nó đi kèm báo cáo, không thay báo cáo. Số liệu khớp với báo cáo Câu 3–4.

## 1. Những phần nhóm tự cài đặt

Tất cả phép tính cốt lõi đều do nhóm tự viết, **không dùng OpenCV**:

| Việc | Hàm | File |
|---|---|---|
| Đổi RGB → HSV | `rgb_sang_hsv` | `src/tu_cai_dat.py` |
| Histogram 8×4×4 ô màu | `chi_so_o_mau`, `histogram_hsv` | `src/tu_cai_dat.py` |
| Hộp bao | `hop_bao` | `src/tu_cai_dat.py` |
| Moment m_pq, μ_pq, η_pq, 7 moment Hu | `moment_khong_gian`, `moment_hu` | `src/tu_cai_dat.py` |
| Loang BFS, gán nhãn liên thông | `loang`, `gan_nhan_lien_thong` | `src/tu_cai_dat.py` |
| Khoảng cách L1, L2, trung vị | `khoang_cach_l1`, `khoang_cach_l2`, `trung_vi` | `src/tu_cai_dat.py` |
| GLCM 4 hướng, 4 chỉ số | `glcm_direction`, `compute_glcm` | `src/features.py` |
| Histogram RGB có trọng số (PWH) | `pwh_joint_rgb` | `src/features.py` |
| Màu thân C10 | `conditional_profile` | `src/features.py` |
| Chuẩn hóa z-score, thang trung vị | `fit`, `transform` | `src/features.py` |
| VP-tree (dựng cây, tìm k láng giềng) | `VPTree._build`, `VPTree.query` | `src/search.py` |
| Tách nền ảnh truy vấn (màu nền, Otsu, phép đóng, liên thông) | `tach_nen_tu_viet`, `nguong_otsu`, `gian_no`, `co_lai` | `src/image_processing.py` |
| Lấp lỗ kín trong mask | `fill_enclosed` | `src/image_processing.py` |

Thư viện chỉ dùng cho việc phụ trợ: NumPy (chứa mảng, cộng/nhân mảng), Pillow (đọc/ghi file ảnh, co ảnh), Tkinter (giao diện), PyMongo (kết nối MongoDB). BiRefNet là tùy chọn, dùng để chuẩn bị mask cho 500 ảnh kho, không nằm trong luồng mặc định.

**Kiểm chứng:** `tools/so_sanh_tu_cai_dat.py` so hàm tự viết với OpenCV trên 500 ảnh: 0 khác biệt. Lệnh `CHAY_DEMO.cmd check --full` trích lại 500 ảnh bằng code mới: vector, scaler và 500 truy vấn cây đều khớp snapshot cũ.

## 2. Định nghĩa từng bộ đặc trưng

Mọi đặc trưng chỉ tính trên pixel thuộc mask chai (M(x,y) = 1).

### HSV128 — histogram HSV toàn vùng chai
- **Định nghĩa:** H chia 8 khoảng, S và V mỗi kênh chia 4 khoảng, tổng 128 ô. Ô j = (bH·4 + bS)·4 + bV. Giá trị p_j = (số pixel thuộc ô j) / N.
- **Code:** `features.region_histogram` gọi `tu_cai_dat.histogram_hsv`.
- **Dạng:** vào ảnh HSV 400×300×3 uint8 và mask 400×300; ra 128 số thực, tổng = 1.
- **So sánh:** L1.

### HSV384 — histogram HSV theo 3 dải
- **Định nghĩa:** chia chiều cao hộp bao thành 3 dải [y₀, y₀+⌊h/3⌋, y₀+⌊2h/3⌋, y₀+h]. Mỗi dải có một histogram 128 ô, chuẩn hóa theo số pixel của dải đó.
- **Code:** `features.compute_color_shape_features`.
- **Dạng:** 384 số = 3 × 128, mỗi khối có tổng = 1.
- **So sánh:** L1. Theo slide 15: chia vùng để giữ vị trí màu.

### Shape9 — hình dạng
- **Định nghĩa:** [w/h, extent = N/(w·h), ℓ₁..ℓ₇] với ℓᵢ = −sign(hᵢ)·log₁₀|hᵢ|, hᵢ là 7 moment Hu.
- **Code:** `features.compute_color_shape_features` gọi `tu_cai_dat.hop_bao` và `tu_cai_dat.moment_hu`.
- **Dạng:** 9 số thực.
- **So sánh:** z-score từng chiều, rồi L2. Theo slide 19 (hình chữ nhật bao) và slide 25 (moment).

### GLCM4 — kết cấu
- **Định nghĩa:** xám g = 0,299R + 0,587G + 0,114B, lượng tử 16 mức. Bốn độ lệch (1,0), (1,1), (0,1), (−1,1). P = (C + Cᵀ)/(2n). Contrast = ΣΣ(i−j)²P, Homogeneity = ΣΣP/(1+(i−j)²), Energy = √ΣΣP², Correlation = ΣΣ(i−μx)(j−μy)P/(σxσy). Lấy trung bình 4 hướng.
- **Code:** `features.compute_glcm`, `features.glcm_direction`.
- **Dạng:** 4 số.
- **So sánh:** z-score rồi L2.

### PWH192 — histogram RGB có trọng số theo 3 dải
- **Định nghĩa (slide 14):** 64 màu đại diện là tâm lưới 4×4×4 trong RGB. Mỗi pixel p bỏ phiếu cho cả 64 màu, uᵢ = 1/(‖p−cᵢ‖/√3 + 1/255), rồi chuẩn hóa để tổng phiếu = 1. Làm cho từng dải trong 3 dải.
- **Code:** `features.pwh_joint_rgb`.
- **Dạng:** 192 số = 3 × 64.
- **So sánh:** L1.

### C10 — màu thân chai
- **Định nghĩa:** lấy pixel chai từ 25% chiều cao hộp bao trở xuống. Phần "có màu" của pixel a = (S/255)(V/255) chia vào 2 ô Hue kề nhau (6 ô, Hue là vòng tròn). Phần còn lại 1−a vào 4 ô độ sáng V. Độ tin cậy c = m/(m+0,05), với m là trung bình của a: 6 ô Hue có tổng c, 4 ô V có tổng 1−c.
- **Code:** `features.conditional_profile`.
- **Dạng:** 10 số, tổng = 1.
- **So sánh:** L1. Mục đích là để màu nhãn không lấn át màu thân chai.

## 3. Khoảng cách và xếp hạng

- Với mỗi bộ b: d_b = ‖z_b(q) − z_b(x)‖ / s_b, trong đó s_b là trung vị khoảng cách dương giữa mọi cặp ảnh kho (`features.fit`).
- **D = 0,10·d_HSV128 + 0,10·d_HSV384 + 0,25·d_Shape + 0,05·d_GLCM + 0,20·d_PWH + 0,30·d_C10** (`search.distance`, `features.contributions`).
- **Độ tương đồng S = 1/(1+D).** Top-5 xếp D tăng dần, tức là S giảm dần, đúng như đề yêu cầu.

## 4. CSDL MongoDB (`src/database.py`)

| Collection | Mỗi document | Vai trò |
|---|---|---|
| `images` | `_id` = mã ảnh; bytes ảnh, tên file, kích thước, SHA-256 | Lưu ảnh gốc |
| `pwh_body_features` | `_id` = snapshot:mã ảnh; `image_id`, `record.features` = 6 vector | **Đặc trưng của từng ảnh**: khi tìm kiếm, vector được đọc từ đây |
| `pwh_body_indexes` | `_id` = mã snapshot; scaler, vector đóng gói, cây VP-tree | Tham số chuẩn hóa và chỉ mục |

Liên kết: `images._id` = `pwh_body_features.image_id`. Collection `pwh_body_features` có chỉ mục duy nhất (snapshot_id, image_id).

## 5. Code chạy như thế nào

**Xây CSDL** (`CHAY_DEMO.cmd init-db`):
`app.main` → `Repository.initialize_database` → với mỗi ảnh: ghi `images`, ghi `pwh_body_features` (6 vector) → ghi `pwh_body_indexes` → đọc lại để kiểm tra.
(Dựng lại vector từ ảnh: `CHAY_DEMO.cmd build`, tức `manage.rebuild` → `features.extract` cho 500 ảnh → `features.fit` → `VPTree`.)

**Truy vấn** (giao diện hoặc `CHAY_DEMO.cmd search --image ... --output ...`):
1. `image_processing.read_query`: đọc ảnh, xoay theo EXIF, đưa về khung 300×400.
2. Có mask thì dùng mask đó. Không có thì gọi `image_processing.tach_nen_tu_viet` (mặc định) hoặc BiRefNet (tùy chọn).
3. `image_processing.resolve_mask`: lấp lỗ kín.
4. `features.extract`: tính 6 vector (727 số).
5. `features.transform` + `features.pack`: chuẩn hóa bằng tham số của kho.
6. `VPTree.query`: tìm 5 ảnh có D nhỏ nhất, sau đó `VPTree.brute` quét toàn bộ để đối chiếu.
7. `features.contributions`: tách D thành đóng góp của 6 bộ. Ghi `results.json` (có D, S, đóng góp), `query_features.json` và ảnh `top5.jpg`.

## 6. Câu hỏi có thể gặp và gợi ý trả lời

- **"Em có dùng thư viện không?"** Phần đặc trưng, khoảng cách, chỉ mục và tách nền mặc định đều tự viết, nằm trong `tu_cai_dat.py`, `features.py`, `search.py`. Nhóm có công cụ chứng minh kết quả trùng với OpenCV trên 500 ảnh.
- **"Mask của 500 ảnh kho lấy ở đâu?"** Nói thật: mask kho được chuẩn bị bằng mô hình tách nền có sẵn (BiRefNet), nhóm rà lại bằng mắt và lấp lỗ bằng code của nhóm. Với ảnh truy vấn, mặc định dùng bộ tách nền nhóm tự viết. Bộ này tốt với ảnh nền trơn, còn với nền rối thì nên cung cấp mask.
- **"Sao báo cáo Câu 2 có 4 bộ mà hệ thống có 6?"** Khi thử nghiệm, 4 bộ ban đầu nhầm màu ở vài ca vì nhãn sáng lấn át màu thân. Nhóm thêm PWH (đúng kỹ thuật histogram có trọng số ở slide 14) và C10 (tách màu thân khỏi màu nhãn). Báo cáo Câu 3–4 đã trình bày đủ 6 bộ và số liệu so sánh (mục 4c.4).
- **"VP-tree là gì, sao không dùng cây k-d?"** VP-tree giống cây k-d ở chỗ mỗi nút chia đôi dữ liệu, nhưng chia theo khoảng cách tới một điểm mốc chứ không theo trục. Vector có 727 chiều và khoảng cách trộn L1 với L2, nên không chia theo trục được. Với 500 ảnh thì quét toàn bộ vẫn nhanh hơn (báo cáo 4c.6 đã ghi). Cây được giữ để thể hiện cấu trúc chỉ mục và sẽ có lợi khi kho lớn hơn.
- **"Bộ dữ liệu có nền rối, có tay cầm?"** Thừa nhận giới hạn. Đặc trưng chỉ tính trên vùng mask, nên nền không đi vào vector. Hướng cải thiện là chụp lại với nền trơn và tỉ lệ khung đồng đều.
- **"Trọng số 0,7/0,25/0,05 ở đâu ra?"** Chọn qua đối chứng trên 8 truy vấn phát triển (báo cáo 4c.5). Đây là giới hạn: tập đánh giá còn nhỏ.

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

Thư viện chỉ dùng cho việc phụ trợ: NumPy (chứa mảng, cộng/nhân mảng), Pillow (đọc/ghi file ảnh, co ảnh), Tkinter (giao diện), PyMongo (kết nối MongoDB). BiRefNet chỉ được dùng để chuẩn bị mask cho 500 ảnh kho, ứng dụng không chạy nó.

**Kiểm chứng:** `tools/so_sanh_tu_cai_dat.py` so hàm tự viết với OpenCV trên 500 ảnh: 0 khác biệt. Lệnh `CHAY_DEMO.cmd check --full` trích lại 500 ảnh bằng code mới: vector, scaler và 500 truy vấn cây đều khớp snapshot.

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
- **So sánh:** L1. Theo slide 16: chia vùng để giữ vị trí màu.

### Shape9 — hình dạng
- **Định nghĩa:** [w/h, extent = N/(w·h), ℓ₁..ℓ₇] với ℓᵢ = −sign(hᵢ)·log₁₀|hᵢ|, hᵢ là 7 moment Hu.
- **Code:** `features.compute_color_shape_features` gọi `tu_cai_dat.hop_bao` và `tu_cai_dat.moment_hu`.
- **Dạng:** 9 số thực.
- **So sánh:** z-score từng chiều, rồi L2. Theo slide 20 (hình chữ nhật bao) và slide 25 (moment).

### GLCM4 — kết cấu
- **Định nghĩa:** xám g = 0,299R + 0,587G + 0,114B, lượng tử 16 mức. Bốn độ lệch (1,0), (1,1), (0,1), (−1,1). P = (C + Cᵀ)/(2n). Contrast = ΣΣ(i−j)²P, Homogeneity = ΣΣP/(1+(i−j)²), Energy = √ΣΣP², Correlation = ΣΣ(i−μx)(j−μy)P/(σxσy). Lấy trung bình 4 hướng.
- **Code:** `features.compute_glcm`, `features.glcm_direction`.
- **Dạng:** 4 số.
- **So sánh:** z-score rồi L2.

### PWH192 — histogram RGB có trọng số theo 3 dải
- **Định nghĩa (slide 15):** 64 màu đại diện là tâm lưới 4×4×4 trong RGB. Mỗi pixel p bỏ phiếu cho cả 64 màu, uᵢ = 1/(‖p−cᵢ‖/√3 + 1/255), rồi chuẩn hóa để tổng phiếu = 1. Làm cho từng dải trong 3 dải.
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
| `images` | `_id` = mã ảnh; bytes ảnh, tên file, kích thước; bytes mask cuối (PNG) | Lưu ảnh gốc và mask; ảnh Top-5 đọc từ đây |
| `pwh_body_features` | `_id` = snapshot:mã ảnh; `image_id`, `features` = 6 vector | **Đặc trưng của từng ảnh**: khi tìm kiếm, vector được đọc từ đây |
| `pwh_body_indexes` | `_id` = mã snapshot; `ids`, `scalers`, `blocks` (vector đã chuẩn hóa), `tree` (cây VP-tree) | Tham số chuẩn hóa và chỉ mục |

Liên kết: `images._id` = `pwh_body_features.image_id`. Collection `pwh_body_features` có chỉ mục duy nhất (snapshot_id, image_id).

## 5. Code chạy như thế nào

**Xây CSDL** (`CHAY_DEMO.cmd init-db`):
`app.main` → `Repository.initialize_database` → với mỗi ảnh: ghi `images`, ghi `pwh_body_features` (6 vector) → ghi `pwh_body_indexes` → đọc lại để kiểm tra.
(Dựng lại vector từ ảnh: `CHAY_DEMO.cmd build`, tức `manage.rebuild` → `features.extract` cho 500 ảnh → `features.fit` → `VPTree`.)

**Truy vấn** (giao diện hoặc `CHAY_DEMO.cmd search --image ... --output ...`):
1. `image_processing.read_query`: đọc ảnh, xoay theo EXIF, đưa về khung 300×400.
2. Có mask thì dùng mask đó. Không có thì gọi `image_processing.tach_nen_tu_viet`.
3. `image_processing.resolve_mask`: lấp lỗ kín.
4. `features.extract`: tính 6 vector (727 số).
5. `features.transform` + `features.pack`: chuẩn hóa bằng tham số của kho.
6. `VPTree.query`: tìm 5 ảnh có D nhỏ nhất, sau đó `VPTree.brute` quét toàn bộ để đối chiếu.
7. `features.contributions`: tách D thành đóng góp của 6 bộ. Ghi `results.json` (có D, S, đóng góp), `query_features.json` và ảnh `top5.jpg`.

## 6. Câu hỏi có thể gặp và gợi ý trả lời

- **"Em có dùng thư viện không?"** Phần đặc trưng, khoảng cách, chỉ mục và tách nền ảnh truy vấn đều tự viết, nằm trong `tu_cai_dat.py`, `features.py`, `search.py`. Nhóm có công cụ chứng minh kết quả trùng với OpenCV trên 500 ảnh.
- **"Mask của 500 ảnh kho lấy ở đâu?"** Nói thật: mask kho được chuẩn bị bằng mô hình tách nền có sẵn (BiRefNet), nhóm rà lại bằng mắt và lấp lỗ bằng code của nhóm. Với ảnh truy vấn, hệ thống dùng bộ tách nền nhóm tự viết. Bộ này tốt với ảnh nền trơn, còn với nền rối thì nên cung cấp mask.
- **"Sao báo cáo Câu 2 có 4 bộ mà hệ thống có 6?"** Khi thử nghiệm, 4 bộ ban đầu nhầm màu ở vài ca vì nhãn sáng lấn át màu thân. Nhóm thêm PWH (đúng kỹ thuật histogram có trọng số ở slide 15) và C10 (tách màu thân khỏi màu nhãn). Báo cáo Câu 3–4 đã trình bày đủ 6 bộ và số liệu so sánh (mục 4c.4).
- **"VP-tree là gì, sao không dùng cây k-d?"** VP-tree giống cây k-d ở chỗ mỗi nút chia đôi dữ liệu, nhưng chia theo khoảng cách tới một điểm mốc chứ không theo trục. Vector có 727 chiều và khoảng cách trộn L1 với L2, nên không chia theo trục được. Với 500 ảnh thì quét toàn bộ vẫn nhanh hơn (báo cáo 4c.6 đã ghi). Cây được giữ để thể hiện cấu trúc chỉ mục và sẽ có lợi khi kho lớn hơn.
- **"Bộ dữ liệu có nền rối, có tay cầm?"** Thừa nhận giới hạn. Đặc trưng chỉ tính trên vùng mask, nên nền không đi vào vector. Hướng cải thiện là chụp lại với nền trơn và tỉ lệ khung đồng đều.
- **"Trọng số 0,7/0,25/0,05 ở đâu ra?"** Chọn qua đối chứng trên 8 truy vấn phát triển (báo cáo 4c.5). Đây là giới hạn: tập đánh giá còn nhỏ.

## 7. Ôn vấn đáp theo 3 người hỏi

Theo kinh nghiệm của các nhóm đã bảo vệ: có 3 người hỏi, mỗi người phụ trách một mảng, thứ tự ngẫu nhiên. Mỗi sinh viên bị hỏi khoảng 5 câu, trả lời hết 5 câu được khoảng 8 điểm, và rất nhiều người vướng ngay câu đầu. Câu đầu thường là câu cơ bản, nên ai trong nhóm cũng phải trả lời trôi chảy mục 7.1 đến 7.3.

### 7.1. Người hỏi về dataset (thường dễ nhất)

| Câu hỏi | Trả lời ngắn |
|---|---|
| Bộ dữ liệu có bao nhiêu ảnh, định dạng, kích thước? | 500 ảnh JPEG, hệ màu RGB, 300 × 400 (rộng × cao), tỉ lệ khung 3/4. Không có hai file trùng hệt (500 mã SHA-256 khác nhau). |
| Kho bây giờ có đúng kho trong báo cáo không? | Khác 10 ảnh. Sau khi nộp nhóm thấy 9 ảnh bị trùng (cùng một ảnh, chỉ khác khung cắt hoặc cỡ) và 1 ảnh nền rối, nên bỏ và thêm 10 ảnh khác; 267 ảnh có nền chưa trắng cũng đã được tô trắng phần ngoài chai (một số ảnh nền màu trơn được giữ nguyên), rồi tính lại chuẩn hóa và cây. Vẫn đủ 500 ảnh. P@5 trong báo cáo là số đo trên kho lúc nộp; kho mới có vài ảnh trong Top-5 chưa chấm nhãn nên chưa tính lại P@5. |
| Ảnh lấy ở đâu? | Nhóm sưu tầm trên mạng. Mỗi ảnh chọn một chai chính, chụp ngang tầm thân chai, chính diện, thấy nắp, cổ, thân, đáy. |
| Chuẩn hóa ảnh thế nào? | Xoay theo EXIF, chuyển RGB, co đồng tỉ lệ (không kéo méo) và đặt giữa khung trắng 300 × 400. Code: `image_processing.canvas_transform`, `apply_canvas`. |
| Các chai giống nhau ở đâu? | Cùng cấu trúc nắp, cổ, vai, thân, đáy; trục chai gần thẳng đứng; có nhãn trên thân. |
| Khác nhau ở đâu? | Dáng (thon hay bè: ví dụ w/h của wine_0567 ≈ 0,25, của wine_0563 ≈ 0,59), màu thân/nắp/nhãn, vị trí nhãn theo chiều cao, kết cấu (chữ, hoa văn). |
| Chai chiếm khung có đều không? | Chưa đều hoàn toàn: chiều cao hộp bao chai / 400 có trung vị 85,25%, nhỏ nhất 50,75%, 50% ảnh nằm trong khoảng 83,25–86,50%. |
| Sao có ảnh có tay, có nền rối? | Thừa nhận giới hạn (báo cáo Câu 1 mục 1.4 đã ghi). Đặc trưng chỉ tính trên mask chai nên nền không vào vector. Hướng cải thiện là chụp lại nền trơn. |
| Tên file sao có add_, wine_, "(1)"? | Hai đợt thu thập; tên file được giữ làm mã ảnh để đối chiếu ảnh, mask và đặc trưng. "(1)" là một phần của mã. |
| Mask là gì, lấy đâu ra? | Ảnh nhị phân 0/255 cùng cỡ ảnh, 255 là pixel chai. Mask kho tạo bằng mô hình tách nền có sẵn, nhóm rà bằng mắt và lấp lỗ bằng code của nhóm (24 mask được sửa). |

### 7.2. Người hỏi về CSDL

| Câu hỏi | Trả lời ngắn |
|---|---|
| Dùng hệ quản trị gì, vì sao? | MongoDB. Mỗi ảnh có 6 vector độ dài khác nhau (727 số), lưu tự nhiên thành mảng trong một document. Nếu dùng bảng SQL thì phải có 727 cột hoặc tách nhiều bảng. MongoDB cũng lưu được bytes ảnh (BSON Binary). |
| Có những collection nào? | `images` (ảnh gốc), `pwh_body_features` (6 vector của từng ảnh), `pwh_body_indexes` (tham số chuẩn hóa, cây VP-tree). Xem mục 4. |
| Ảnh và đặc trưng liên kết thế nào? | Bằng mã ảnh: `images._id` = `pwh_body_features.image_id`. Mỗi document đặc trưng còn có `snapshot_id` cho biết thuộc phiên bản nào. |
| Một document đặc trưng gồm gì? | `_id`, `snapshot_id`, `image_id`, `record` (mã băm ảnh, mã băm mask, `features` gồm 6 mảng: global_color 128, regions 384, shape 9, glcm 4, joint 192, body_conditional 10). |
| Có đánh chỉ mục không? | Có hai loại. MongoDB có chỉ mục duy nhất (snapshot_id, image_id) để tra đặc trưng theo mã ảnh. Còn để tìm ảnh gần nhất theo nội dung thì nhóm tự cài VP-tree, vì MongoDB không hỗ trợ tìm láng giềng với khoảng cách tự định nghĩa. |
| Khi truy vấn, CSDL được dùng thế nào? | Đọc 500 document từ `pwh_body_features` lấy vector, đọc scaler và cây từ `pwh_body_indexes`, rồi trích đặc trưng ảnh mới, tính D tới các ảnh và lấy 5 ảnh nhỏ nhất. Code: `database.Repository`. |
| Thêm một ảnh mới vào kho thì sao? | Trích 6 vector, fit lại tham số chuẩn hóa trên kho mới và dựng lại cây, rồi ghi thành một phiên bản (snapshot) mới (`CHAY_DEMO.cmd build`, `init-db`). Phiên bản cũ vẫn giữ nguyên. |
| Snapshot là gì? | Một phiên bản dữ liệu chạy: vector, tham số chuẩn hóa, cây. Mã snapshot là SHA-256 của nội dung, nên biết chắc đang dùng đúng dữ liệu nào. |
| Liên hệ bài giảng? | Đây là siêu dữ liệu dựa trên nội dung (bài 6): đặc trưng ảnh lưu cùng ảnh. Mô hình document gần với mô hình hướng đối tượng (bài 5): mỗi ảnh là một đối tượng có tập thuộc tính. |

### 7.3. Người hỏi về code (khó nhất, phải mở code ra chỉ)

Chuẩn bị mở sẵn `src/tu_cai_dat.py`, `src/features.py`, `src/search.py`.

| Câu hỏi | Chỉ vào đâu và nói gì |
|---|---|
| Code đổi RGB sang HSV ở đâu? | `tu_cai_dat.rgb_sang_hsv`: V = max, S = 255·(max−min)/max, H theo kênh lớn nhất rồi chia 2 để vào [0,180). |
| Histogram tính thế nào? | `tu_cai_dat.chi_so_o_mau`: bH = ⌊H·8/180⌋, bS = ⌊S·4/256⌋, bV = ⌊V·4/256⌋, j = (bH·4+bS)·4+bV. `histogram_hsv` đếm, `region_histogram` chia cho N. |
| Ba dải chia thế nào? | `compute_color_shape_features`: mốc [y₀, y₀+⌊h/3⌋, y₀+⌊2h/3⌋, y₀+h] theo hộp bao chai. |
| Moment Hu tính thế nào? | `tu_cai_dat.moment_hu`: m_pq → trọng tâm → μ_pq → η_pq = μ_pq/m00^(1+(p+q)/2) → 7 công thức. Sau đó lấy log có dấu trong `features`. |
| GLCM tính thế nào? | `glcm_direction`: đếm cặp mức xám kề nhau trong mask cho từng hướng, đối xứng hóa, chia tổng. `compute_glcm`: 4 chỉ số, lấy trung bình 4 hướng. |
| PWH là gì? | `pwh_joint_rgb`: 64 màu đại diện; mỗi pixel chia phiếu cho cả 64 màu, tỉ lệ nghịch với khoảng cách (slide 15). |
| Khoảng cách tính ở đâu? | `tu_cai_dat.khoang_cach_l1/l2`; tổng hợp D trong `search.distance`; tách đóng góp từng bộ trong `features.contributions`. |
| Sao phải chuẩn hóa? | Các bộ có đơn vị và độ lớn khác nhau. Shape và GLCM dùng z-score; mọi bộ chia cho trung vị khoảng cách trong kho (`features.fit`) để cùng thang trước khi nhân trọng số. |
| VP-tree chạy thế nào? | `VPTree._build`: chọn điểm mốc, chia theo trung vị khoảng cách. `VPTree.query`: đi nhánh gần trước, chỉ sang nhánh kia nếu bất đẳng thức tam giác cho phép. Sau đó `brute` quét toàn bộ để đối chiếu. |
| Chạy chương trình thế nào? | `CHAY_DEMO.cmd init-db` → `CHAY_DEMO.cmd` mở giao diện → chọn ảnh → (mask tùy chọn) → Tìm Top-5. Luồng hàm xem mục 5. |
| Có dùng thư viện không? | Xem mục 1 và câu đầu của mục 6. Có thể mở `tools/so_sanh_tu_cai_dat.py` để chứng minh kết quả tự viết trùng OpenCV. |

**Mẹo:** phân công mỗi người nắm chắc một file, nhưng ai cũng phải nói được luồng ở mục 5 và công thức D ở mục 3, vì câu đầu thường hỏi những phần đó.

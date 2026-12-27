# Từ điển dữ liệu (`rent_clean.csv`)

## Tổng quan

- **Nguồn dữ liệu:** `phongtro123.com` (tin cho thuê phòng trọ khu vực Hà Nội).
- **Quy mô:** **3,660** dòng × **26** cột.
- **Luồng tạo dữ liệu:** `src/crawl.py` (`data/raw/listings.jsonl`) → `src/clean.py` (`data/interim/rent_interim.csv` → `data/processed/rent_clean.csv`) → `src/features.py` (trích đặc trưng tiện ích và sinh tài liệu này).

## 1. Mô tả các cột dữ liệu

| Tên cột | Kiểu dữ liệu | Nhóm | Giá trị thiếu | Mô tả |
|---|---|---|---:|---|
| `listing_id` | `float64` | Định danh | 49 | Mã tin đăng gốc trên phongtro123.com (nếu trích được từ URL). |
| `url` | `str` | Định danh | 0 | Đường dẫn trang chi tiết tin đăng. |
| `title` | `str` | Văn bản | 0 | Tiêu đề tin đăng (đã xóa số điện thoại). |
| `district` | `str` | Vị trí | 0 | Tên quận/huyện/thị xã chuẩn hóa thuộc Hà Nội (24 đơn vị có dữ liệu). |
| `is_urban` | `int64` | Vị trí | 0 | Cờ nội thành: 1 = 12 quận nội thành, 0 = huyện/thị xã ngoại thành. |
| `address_raw` | `str` | Vị trí | 0 | Địa chỉ chi tiết của phòng trọ (đã xóa số điện thoại). |
| `price_vnd` | `int64` | Mục tiêu | 0 | Giá thuê hàng tháng (đơn vị: VNĐ). |
| `price_million` | `float64` | Mục tiêu | 0 | Giá thuê hàng tháng (đơn vị: triệu đồng) — biến mục tiêu chính. |
| `area_m2` | `float64` | Đặc trưng số | 0 | Diện tích phòng (đơn vị: m²). |
| `price_per_m2` | `int64` | Dẫn xuất | 0 | Đơn giá thuê theo diện tích = price_vnd / area_m2 (VNĐ/m², không dùng làm feature khi dự đoán giá để tránh rò rỉ dữ liệu). |
| `khep_kin` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu phòng khép kín / vệ sinh riêng, 0 nếu không đề cập hoặc phủ định. |
| `dieu_hoa` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có điều hòa / máy lạnh, 0 nếu không đề cập hoặc phủ định. |
| `nong_lanh` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có bình nóng lạnh, 0 nếu không đề cập hoặc phủ định. |
| `gac_xep` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có gác xép / gác lửng / có gác, 0 nếu không đề cập hoặc phủ định. |
| `noi_that` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có nội thất (đầy đủ / full đồ / cơ bản), 0 nếu không đề cập hoặc phủ định. |
| `may_giat` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có máy giặt, 0 nếu không đề cập hoặc phủ định. |
| `khong_chung_chu` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu không chung chủ / riêng chủ, 0 nếu không đề cập. |
| `gio_tu_do` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu giờ giấc tự do, 0 nếu không đề cập. |
| `thang_may` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có thang máy, 0 nếu không đề cập hoặc phủ định. |
| `ban_cong` | `int64` | Tiện ích (nhị phân) | 0 | 1 nếu có ban công / logia, 0 nếu không đề cập hoặc phủ định. |
| `amenity_count` | `int64` | Đặc trưng số | 0 | Tổng số tiện ích được ghi nhận trong 10 cờ tiện ích (từ 0 đến 10). |
| `amenities_raw` | `str` | Văn bản | 2048 | Các thẻ tiện ích nổi bật (tích xanh) cào trực tiếp từ trang chi tiết, nối bằng ' \| '. |
| `description` | `str` | Văn bản | 0 | Nội dung mô tả chi tiết tin đăng (đã xóa số điện thoại). |
| `posted_at` | `str` | Thời gian | 0 | Thời điểm đăng tin (định dạng ISO 8601 từ JSON-LD). |
| `updated_at` | `str` | Thời gian | 0 | Thời điểm cập nhật gần nhất (định dạng ISO 8601 từ JSON-LD). |
| `crawled_at` | `str` | Thời gian | 0 | Thời điểm thu thập tin đăng. |

## 2. Thống kê 10 đặc trưng tiện ích

| Đặc trưng | Số tin có (`=1`) | Tỷ lệ (%) | Giá TB khi có (triệu) | Giá TB khi không (triệu) | Regex (`config.py`) |
|---|---:|---:|---:|---:|---|
| `khep_kin` | 1,426 | 39.0% | 3.14 | 3.34 | `\b(khep kin\|wc rieng\|ve sinh rieng\|nvs rieng\|nha ve sinh rieng)\b` |
| `dieu_hoa` | 2,775 | 75.8% | 3.37 | 2.93 | `\b(dieu hoa\|may lanh)\b` |
| `nong_lanh` | 2,095 | 57.2% | 3.27 | 3.25 | `\b(nong lanh\|binh nong lanh)\b` |
| `gac_xep` | 648 | 17.7% | 3.37 | 3.24 | `\b(gac xep\|gac lung\|co gac\|phong lung)\b` |
| `noi_that` | 2,150 | 58.7% | 3.58 | 2.81 | `\b(day du noi that\|full noi that\|full do\|du do\|co noi that\|noi that co ban)\b` |
| `may_giat` | 2,068 | 56.5% | 3.53 | 2.92 | `\b(may giat)\b` |
| `khong_chung_chu` | 1,819 | 49.7% | 3.43 | 3.10 | `\b(khong chung chu\|ko chung chu\|k chung chu\|rieng chu)\b` |
| `gio_tu_do` | 1,753 | 47.9% | 3.45 | 3.10 | `\b(gio giac tu do\|gio tu do\|tu do gio giac\|ra vao tu do)\b` |
| `thang_may` | 1,143 | 31.2% | 4.01 | 2.92 | `\b(thang may)\b` |
| `ban_cong` | 803 | 21.9% | 3.64 | 3.16 | `\b(ban cong\|lo gia\|logia)\b` |

## 3. Lưu ý tái lập và quyền riêng tư

- Toàn bộ số điện thoại trong `title`, `address_raw`, `description` đã được xóa ở bước `src/clean.py`; thông tin liên hệ (`telephone`, `author`) bị bỏ qua ngay từ `src/crawl.py`.
- Dữ liệu đã được **loại trùng trước khi chia train/test** (theo `url`, `listing_id` khác rỗng và bộ tiêu đề chuẩn hóa + giá + diện tích).
- Không sử dụng `price_vnd` hay `price_per_m2` làm đặc trưng đầu vào khi dự đoán `price_million` để tránh rò rỉ dữ liệu mục tiêu (*target leakage*).
- Khi mô tả tự do (`title` + `description`) chứa cụm phủ định như *"không thang máy"*, *"ko có điều hòa"*, cụm phủ định được loại trước khi khớp regex; các thẻ tích xanh trong `amenities_raw` được giữ nguyên.

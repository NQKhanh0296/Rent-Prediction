# Lộ trình 3 tuần – Dự đoán giá thuê trọ Hà Nội

**Quỹ thời gian:** 21 ngày × 1–2 giờ ≈ **30–40 giờ**. Lượng thời gian này khá eo hẹp, nên kế hoạch dưới đây ưu tiên **làm đủ và chắc** thay vì làm nhiều. Những phần đánh dấu *(tùy chọn)* chỉ làm khi còn dư thời gian.

---

## 1. Công nghệ sử dụng

| Hạng mục | Công cụ | Ghi chú |
|---|---|---|
| Ngôn ngữ, môi trường | **Python 3.12**, `venv` + `requirements.txt` | Đơn giản, thầy chạy lại dễ |
| Quản lý code | **Git + GitHub** (repo private) | Commit cuối mỗi buổi |
| Thu thập dữ liệu | **requests + BeautifulSoup4 (lxml)**, `tqdm` | Nếu trang render bằng JS thì dùng **Playwright**. Nếu trang có API JSON công khai thì gọi thẳng bằng requests |
| Xử lý dữ liệu | **pandas, numpy**, `re` (regex), `unidecode` | `unidecode` giúp bỏ dấu tiếng Việt để so khớp địa chỉ và từ khóa |
| Trực quan hóa | **matplotlib, seaborn** (cho báo cáo), **plotly** (cho Streamlit) | |
| Học máy | **scikit-learn**: `Pipeline`, `ColumnTransformer`, `LinearRegression`, `Ridge`, `Lasso`, `RandomForestRegressor`, `SVR`, `MLPRegressor`, `KMeans`, `GridSearchCV`, `KFold`, `permutation_importance` | Mọi thứ đều có trong một thư viện, khớp với nội dung môn học |
| *(tùy chọn)* | XGBoost/LightGBM | Chỉ để so sánh thêm, không bắt buộc |
| Lưu mô hình | `joblib` | |
| Demo | **Streamlit** (app nhiều trang) | Có thể deploy lên Streamlit Community Cloud *(tùy chọn)* |
| Thử nghiệm | Jupyter Notebook (chạy trong VS Code) | Notebook dùng để **khám phá**, còn code chính thức nằm trong `src/` |
| Báo cáo, slide | **LaTeX trên Overleaf** (compiler XeLaTeX, `\usepackage[vietnamese]{babel}`); slide bằng **Beamer** hoặc PowerPoint | |
| Hỗ trợ AI | Trợ lý code | Ghi lại bạn dùng AI cho phần nào để khai báo trong báo cáo |

---

## 2. Cấu trúc thư mục

```text
it3190-rent-prediction/
├── README.TXT                 # cài đặt + thứ tự chạy (bắt buộc nộp)
├── requirements.txt
├── .gitignore                 # bỏ qua .venv/, data/raw/ nếu nặng
├── config.py                  # đường dẫn, RANDOM_STATE=42, danh sách quận, từ khóa tiện ích
│
├── data/
│   ├── raw/                   # dữ liệu crawl gốc (.jsonl), KHÔNG BAO GIỜ sửa tay
│   ├── interim/               # sau khi parse giá/diện tích, chưa lọc
│   └── processed/             # bản sạch cuối cùng: rent_clean.csv + data_dictionary.md
│
├── src/
│   ├── crawl.py               # thu thập link -> chi tiết tin, lưu từng dòng vào raw/
│   ├── clean.py               # parse, chuẩn hóa địa chỉ, loại trùng, ngoại lai, xóa SĐT
│   ├── features.py            # trích đặc trưng bằng regex từ mô tả
│   ├── train.py               # chia tập, pipeline, CV, GridSearch, lưu best model
│   ├── evaluate.py            # bảng chỉ số, ablation, learning curve, phân tích lỗi
│   ├── cluster.py             # KMeans phân khúc + diễn giải
│   └── utils.py               # hàm metric, vẽ hình, lưu hình
│
├── notebooks/
│   ├── 01_explore_source.ipynb    # soi HTML/API trang nguồn
│   ├── 02_eda.ipynb               # phân tích khám phá dữ liệu
│   └── 03_experiments.ipynb       # thử nhanh trước khi đưa vào src/
│
├── models/
│   ├── best_model.joblib
│   └── kmeans.joblib
│
├── results/
│   ├── figures/               # hình do code sinh ra -> chép sang report
│   └── tables/                # results.csv, ablation.csv
│
├── app/
│   ├── Home.py                # streamlit run app/Home.py
│   └── pages/
│       ├── 1_Du_doan_gia.py
│       ├── 2_Kham_pha_du_lieu.py
│       └── 3_Phan_khuc.py
│
└── report/
    ├── main.tex
    ├── chapters/              # 01_dat_van_de.tex, 02_du_lieu.tex, ...
    ├── figures/
    ├── refs.bib
    └── slides/
```

**Nguyên tắc tổ chức (giúp ghi điểm "tái lập"):**
- Dữ liệu chạy theo một chiều: `raw → interim → processed`. Mỗi bước do một script sinh ra, nên chạy lại từ đầu sẽ ra đúng kết quả cũ.
- Mọi chỗ có yếu tố ngẫu nhiên đều dùng chung `RANDOM_STATE` trong `config.py`.
- Hình trong báo cáo phải **do code sinh ra**, không chụp màn hình.
- Thứ tự chạy ghi trong README.TXT: `crawl.py → clean.py → features.py → train.py → evaluate.py → cluster.py → streamlit run app/Home.py`.

---

## 3. Lộ trình theo ngày

Ký hiệu: ⏱ thời gian ước tính · 📦 sản phẩm cuối buổi · 📖 kiến thức nên ôn song song (đọc kèm khi làm phần đó)

### Tuần 1 (14/11 – 20/11): Dữ liệu

| Ngày | Việc làm | ⏱ | 📦 Sản phẩm | 📖 Ôn |
|---|---|---|---|---|
| **T7 14/11** | Tạo repo, venv, cấu trúc thư mục. Soi 1–2 trang nguồn (HTML hay API JSON? có bị chặn không? `robots.txt` ghi gì?) | 1.5h | Repo + `01_explore_source.ipynb` | L2: thu thập dữ liệu |
| **CN 15/11** | Viết **đề xuất 1 trang** gửi thầy. Viết crawler trang danh sách để thu link tin đăng | 2h | Đề xuất đã gửi + `links.txt` | |
| **T2 16/11** | Crawler trang chi tiết: tiêu đề, giá (dạng chữ), diện tích, địa chỉ, mô tả, ngày đăng, url. **Ghi từng dòng vào `.jsonl`** để lỡ chết giữa chừng cũng không mất dữ liệu | 2h | `crawl.py` chạy được | |
| **T3 17/11** | Cho crawler chạy nền (3–4k tin × 1.5s ≈ 1.5h). Trong lúc chờ, viết hàm parse giá và diện tích ("3tr5", "3.500.000đ", "25 m²") | 1.5h | `raw/*.jsonl`, hàm parse | L2: làm sạch |
| **T4 18/11** | `clean.py`: quy địa chỉ về quận, **loại trùng** (theo url và theo tiêu đề+giá+diện tích), xóa SĐT, lọc ngoại lai (luật thực tế + IQR) | 2h | `interim/` → `processed/` | L2: ngoại lai, thiếu dữ liệu |
| **T5 19/11** | `features.py`: khoảng 10 cờ tiện ích bằng regex (khép kín, điều hòa, nóng lạnh, gác xép, nội thất, máy giặt, chung chủ, giờ tự do, thang máy, ban công). Viết `data_dictionary.md` | 1.5h | `rent_clean.csv` | |
| **T6 20/11** | EDA: phân phối giá (so sánh trước và sau log), giá theo quận, tương quan, ảnh hưởng của từng tiện ích | 2h | `02_eda.ipynb` + 5–6 hình | |

> ✅ **Checkpoint tuần 1:** có bộ dữ liệu sạch khoảng 2–4k dòng cùng các hình EDA. Nếu chưa đạt thì dừng crawl thêm và dùng ngay lượng dữ liệu đang có.

### Tuần 2 (21/11 – 27/11): Mô hình và thực nghiệm

| Ngày | Việc làm | ⏱ | 📦 Sản phẩm | 📖 Ôn |
|---|---|---|---|---|
| **T7 21/11** | Chia train/test 80/20 (tập test giữ riêng đến cuối). Dựng `Pipeline` + `ColumnTransformer` (OneHot cho quận, Scaler cho biến số). Chạy **baseline trung vị theo quận** và **Linear Regression**. Viết hàm tính MAE/RMSE/R²/MAPE | 2h | `train.py` khung | L3, L7 |
| **CN 22/11** | Ridge/Lasso + 5-fold CV. So sánh target gốc với `log(price)` | 1.5h | Kết quả CV dòng 1–4 | Điều chuẩn (đọc trước) |
| **T2 23/11** | Random Forest + GridSearch (`n_estimators`, `max_depth`, `min_samples_leaf`) | 1.5h | Kết quả RF | L4 |
| **T3 24/11** | SVR (C, gamma, epsilon) + MLPRegressor (số lớp, alpha). **Lưu ý phải scale dữ liệu** | 2h | Kết quả SVR, MLP | L5, L6 |
| **T4 25/11** | Đánh giá các mô hình trên tập test → `results.csv`. **Ablation**: chạy lại khi bỏ các đặc trưng regex. Vẽ learning curve | 2h | Bảng so sánh + ablation | L7 |
| **T5 26/11** | Phân tích lỗi (top 20 tin bị dự đoán sai nhiều nhất), permutation importance, hệ số Lasso. Lưu `best_model.joblib` | 1.5h | Hình + nhận xét | |
| **T6 27/11** | `cluster.py`: KMeans, chọn k bằng elbow + silhouette, mô tả từng cụm (giá, diện tích, tiện ích, quận). *(Tùy chọn)* so sánh thêm với Agglomerative | 2h | `kmeans.joblib` + bảng mô tả cụm | L8–9: silhouette, DB, CH |

> ✅ **Checkpoint tuần 2:** có bảng kết quả, có mô hình tốt nhất, có các cụm phân khúc, và **mỗi hình đều đi kèm 1–2 câu nhận xét** (để dùng luôn cho báo cáo).

### Tuần 3 (28/11 – 04/12): Sản phẩm, báo cáo, slide

| Ngày | Việc làm | ⏱ | 📦 Sản phẩm |
|---|---|---|---|
| **T7 28/11** | Streamlit trang **Dự đoán giá**: form nhập → giá dự đoán + khoảng sai số (±MAE), đánh giá "đắt/rẻ so với thị trường" | 2h | `1_Du_doan_gia.py` |
| **CN 29/11** | Trang **Khám phá dữ liệu** + **Phân khúc** (biểu đồ plotly). Đóng băng code, không thêm tính năng mới | 2h | App hoàn chỉnh |
| **T2 30/11** | LaTeX: khung báo cáo + chương Đặt vấn đề + chương Dữ liệu | 2h | 2 chương |
| **T3 01/12** | Chương Phương pháp + chương Thực nghiệm | 2h | 2 chương |
| **T4 02/12** | Kết quả, Phát hiện mới, Hạn chế, Khó khăn, **khai báo thư viện và AI**, tài liệu tham khảo | 2h | Báo cáo bản nháp đủ |
| **T5 03/12** | Làm slide (12–15 trang). Viết README.TXT. **Thử tái lập**: clone repo vào thư mục mới, tạo venv mới, chạy lại từ đầu | 2h | Slide + README |
| **T6 04/12** | Quay video demo dự phòng, tập nói đúng 15 phút, đóng gói `.zip` | 1.5h | Bộ nộp hoàn chỉnh |
| **T7–CN 05–06/12** | **Dự phòng** cho phần bị trễ; soạn sẵn câu trả lời cho các câu hỏi thầy có thể đặt | – | |

---

## 4. Nếu trễ tiến độ thì cắt gì?

| ✂️ Có thể cắt / rút gọn | 🔒 Không được cắt |
|---|---|
| Crawl nguồn thứ hai, geocode khoảng cách tới trường | Loại trùng **trước khi** chia tập |
| GridSearch rộng cho MLP/SVR (dùng lưới nhỏ) | Baseline trung vị + 5-fold CV |
| Streamlit nhiều trang (gộp thành 1 trang) | Thí nghiệm ablation đặc trưng tự trích |
| Deploy lên cloud, XGBoost, Agglomerative | Đủ các mục báo cáo theo slide 15 + khai báo nguồn |

> [!TIP]
> Cuối tuần nếu có 3–4 giờ thì làm dồn để lấy dư thời gian cho tuần 3. Đó là tuần dễ vỡ kế hoạch nhất vì phải viết báo cáo.

> **Bản GitHub:** Repository chỉ chứa code và kết quả đã chạy; không kèm thư mục `Dataset` hoặc file ZIP. Để chạy preprocessing, replay, validation hoặc training, cần bổ sung `Dataset` từ bộ bàn giao đầy đủ vào cùng cấp với `code` và `results`. Các lệnh bên dưới giả định dữ liệu này đã được bổ sung. `MANIFEST.csv` và `Dataset/README.md` được nhắc đến trong cấu trúc bàn giao đầy đủ, không nằm trong bản GitHub này.
# Bàn giao mô hình Recent

Gói này chỉ giữ **Recent tham chiếu half26/eta4/beta0.25**, hai đầu XGBoost health/rate và **Gamma G0** để xuất phân phối RUL. Code được tách khỏi các runner nghiên cứu, bỏ các họ hiệu chỉnh khác và các ablation. Không cần import file ở bên ngoài `Final`.

## 1. Cấu trúc và thứ tự đọc

```text
Final/
├── README.md
├── MANIFEST.csv                 # Danh mục và SHA-256 các file bàn giao
├── Dataset/
│   ├── README.md                # Nguồn, cấu trúc và giới hạn dữ liệu
│   ├── raw/                     # 12 CSV DKA gốc
│   ├── daily/                   # Daily power/weather sums dùng để tái lập
│   ├── processed/               # 12 NPZ tuần + source OOF predictions
│   └── metadata/                # Metadata site và cấu hình outer fold
├── code/                       # Toàn bộ code core, một cấp duy nhất
│   ├── paths.py
│   ├── raw_weather.py
│   ├── power_filter.py
│   ├── preprocessing.py
│   ├── kalman.py
│   ├── recent.py
│   ├── readout.py
│   ├── gamma.py
│   ├── pipeline.py
│   ├── train.py
│   ├── validate.py
│   └── requirements.txt
└── results/
    ├── README.md                # Bối cảnh chạy và cách đọc từng bảng
    ├── health_rate.csv
    ├── health_rate_summary.csv
    ├── rul_predictions.csv
    ├── rul_summary.csv
    ├── rul_by_threshold.csv
    ├── rul_by_site_threshold.csv
    ├── validation.json
    ├── models/                 # 6 outer-fold model; JSON XGBoost và G0
    └── context/                # Cấu hình, môi trường cũ, truy nguồn file
```

Đọc README này → [Dataset/README.md](Dataset/README.md) → [results/README.md](results/README.md). Khi đọc code, theo `preprocessing.py` → `kalman.py` → `recent.py` → `readout.py` → `gamma.py` → `pipeline.py`. `train.py` cho thấy cách học heads và Gamma bằng dữ liệu nguồn.

## 2. Bài toán và định nghĩa

Dự báo **Remaining Useful Life (RUL), đơn vị tuần**, của từng site điện mặt trời DKA. Tại tuần `C`, mô hình dùng dữ liệu đã quan sát để dự báo thời gian còn lại đến khi hiệu suất xuống dưới một ngưỡng. Telemetry gốc được quy về weather-corrected performance ratio (WCPR) theo tuần, sau đó suy ra health và tốc độ suy giảm.

`q` là health teacher hồi cứu; `H` là health dự báo; `r` là mức giảm health **trong 52 tuần**. Hệ số `factor` đưa thang chuẩn hóa về thang áp ngưỡng. Endpoint `E_theta` là **tuần bắt đầu đầu tiên của 13 tuần liên tiếp** có `factor*q <= theta` và hữu hạn; nhãn `T=E_theta-C`. Đây là nhãn suy giảm theo teacher, chưa phải ngày hỏng vật lý đã được kiểm chứng độc lập. Không dùng q/EOL/T làm đầu vào suy luận.

Ngưỡng chấm: 90%, 87,5%, 85%. Sáu site có EOL85 được đánh giá: 3, 7, 8, 10, 16A, 20. Mỗi site/ngưỡng có13 origin cách nhau4 tuần trong52 tuần trước endpoint: **234 dòng cho mỗi mô hình**. Nguồn học gồm11 site còn lại trong tổng12 site.

## 3. Kiến trúc giữ lại

```text
Raw telemetry
  → POA/PVWatts/weather-expected daily power
  → robust causal daily power filter v3
  → WCPR tuần, frozen mask/normalizer
  → ba trajectory Kalman độc lập Q1/Q4/Q16
  → Recent selector dựa trên forecast F13/F26 đã trưởng thành
  → context107 chiều + native health/rate
  → hai XGBoost residual heads
  → H, r
      ├── ngoại suy tuyến tính → RUL điểm
      └── Gamma G0 → CDF, median, q05–q95
```

### Kalman và Recent

Trạng thái Kalman có6 chiều: level, slope và hai cặp harmonic mùa. Noise quan sát xử lý robust Student-t với4 bậc tự do. Bank gồm Q1/Q4/Q16, chỉ nhân phương sai acceleration của slope, không nhân toàn bộ Q. Nhật ký sự kiện tác động vào `Rs`; quality còn phụ thuộc chuỗi quan sát hợp lệ và mức sửa power.

Recent chấm các forecast F13/F26 đã phát hành trước đó, đóng băng tại origin. Chỉ outcome có maturity **trước** tuần hiện tại được dùng. Loss Huber kappa0.005/scale0.003, tương đối so Q1; cửa sổ outcome104 tuần, exponential half-life26 tuần, prior `[.80,.15,.05]`, eta4. Support thấp thì co target về Q1. Trọng số cập nhật `0.75*w_old+0.25*target` khi quality hợp lệ, giữ nguyên khi không hợp lệ. Half-life26 không phải cửa sổ fit lại Kalman.

Context107 được dựng lại bằng code từ lịch sử health đã phát hành, thống kê observation, lịch và coverage. Không cần feature-cache107 chiều của runner cũ. Hai XGBoost học residual health và rate từ site nguồn; hai seed5000/5001 được trung bình. Rate target là slope suy giảm khớp quỹ đạo teacher52 tuần tới, không phải gradient tức thời. Rate đầu ra được floor tại1e-4. Code không feedback hiệu chỉnh XGBoost trở lại bank.

### RUL điểm và Gamma G0

```text
d       = max(1000*(factor*H-theta), 0.001)
nu      = 1000*factor*max(r,1e-4)/52
RUL     = clip(d/nu, 1, 1560)
Loss(t) ~ Gamma(shape=nu*t/beta, scale=beta)
D0      = max(d + sigma*Z, 0.001), Z~Normal(0,1)
F(t)    = E[P(Loss(t)>=D0)]
```

G0 chỉ học **log(beta), log(sigma)**, không có bias nhân tốc độ hoặc bias cộng khoảng cách. Fit CRPS trên dự báo ngoài fold của site nguồn, cân bằng site×threshold; final CDF dùng tích phân stable Gauss–Legendre64 node và mass clamped-normal. Median và dải90% lấy từ CDF. CRPS chấm trên lưới0–1560 tuần, không phải đuôi vô hạn.

Gamma không cải thiện mặc định chỉ vì có phân phối: trong kết quả giữ lại, G0 có interval quá rộng. Không gọi G0 là mô hình tốt hơn RUL điểm theo mọi metric.

## 4. Kết quả giữ lại và bối cảnh

Các bảng đã chạy từ thí nghiệm gốc; việc sắp xếp lại không tạo ra một benchmark mới. RUL lấy từ lượt stable ngày16/11/2026, stream `recent_reference`, chỉ model `point` và `G0`. Health/rate lấy từ lượt Recent ngày15/11/2026, variant `fixed_h26_e4_b0.25`, readout `refit`.

| Đầu ra | MAE (tuần) | CRPS (tuần) | Coverage90 | Width90 (tuần) |
|---|---:|---:|---:|---:|
| Recent điểm | 17.2846 | 17.2846* | — | — |
| Recent + Gamma G0 | 17.2844 | 35.9912 | 1.0000 | 420.4634 |

`*` CRPS của phân phối suy biến bằng MAE; đây không phải một dải90% riêng của model điểm. Các số trên cùng234 origin, ba ngưỡng. Riêng85%, Recent điểm MAE khoảng9,2704 tuần. Đọc [rul_by_threshold.csv](results/rul_by_threshold.csv) để tránh suy rộng kết quả từ ngưỡng này sang ngưỡng khác.

Health/rate có toàn bộ1078 origin phát hành của sáu held site, **không phải cùng cohort234 dòng RUL**. Bảng ghi rõ nhãn teacher và cờ support để không vô tình chấm các origin sau EOL hoặc không đủ follow-up52 tuần. Xem bối cảnh và từ điển cột trong `results/README.md`.

## 5. Cài đặt và chạy

Mở terminal tại `Final`; khuyến nghị Python3.11+ trong môi trường riêng:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
python -X utf8 -B code/validate.py
```

XGBoost3.4.1 được dùng để đọc/xuất lại heads trong lần refactor và đã kiểm tra khớp predictions. Môi trường Gamma stable ban đầu ghi3.1.1; [original_environment.json](results/context/original_environment.json) giữ lại thông tin đó. Requirements là danh sách dependency, chưa phải lockfile tái lập toàn bộ phiên bản transitive.

```powershell
# Replay outer model không dùng nhãn test; xuất toàn bộ origin cho site
python -X utf8 -B code/pipeline.py --site DKA_site_3 --held DKA_site_3 --threshold 0.85

# Tái lập daily → weekly bằng daily sums đóng gói
python -X utf8 -B code/preprocessing.py --site DKA_site_3

# Dựng daily sums từ raw CSV rồi qua cùng bộ lọc
python -X utf8 -B code/preprocessing.py --site DKA_site_3 --from-raw

# Refit một outer fold: heads và source-only OOF Gamma
python -X utf8 -B code/train.py --held DKA_site_3
```

Replay/preprocessing ghi vào `results/recomputed/`. Train ghi vào `results/retrained/{held}/`, giữ model bàn giao trong `results/models/`. Runner pipeline mặc định đọc model bàn giao; không tự chuyển sang model vừa train. `held` chọn outer-fold model được học không dùng site đó, không phải feature; dùng đúng `held=site` khi tái lập LOSO.

Train dùng11 nguồn,3 fold tách toàn site để tạo OOF, rồi fit G0 bằng5 site EOL nguồn. Các cấu hình KF/XGBoost và warm-start Gamma nguồn được đóng băng trong metadata. Đây là tái lập **có điều kiện trên upstream đã chọn**, không phải tìm lại mọi hyperparameter từ đầu.

## 6. Đã xác minh gì?

[validation.json](results/validation.json) ghi kiểm tra trên sáu held site: bank→Recent→XGBoost tái tạo health/rate; công thức điểm khớp predictions; G0 median/quantile/CRPS khớp bảng cũ. Daily→weekly của site3 cũng khớp chuỗi tuần đóng gói. Sai khác chỉ ở mức floating point. Source mới không import runner nghiên cứu cũ.

Đã chạy thử refit một fold site3: heads khớp chính xác đầu ra model bàn giao và G0 cho lại đúng tham số gốc. Fold audit và kết quả ở [refit_smoke.json](results/context/refit_smoke.json); không coi đây là đã train lại đủ sáu fold.

Đã chạy cả raw CSV → daily weather → WCPR tuần cho site3; chuỗi tuần khớp chính xác archive. Xem [raw_preprocessing_smoke.json](results/context/raw_preprocessing_smoke.json). Các site còn lại đã kiểm tra bằng replay input tuần, chưa chạy lại raw preprocessing trong lần tinh giản này.

Raw→weather cần pvlib và giữ công thức/metadata gốc, nhưng **không tự chọn lại teacher hồi cứu, mask lựa chọn lịch sử và normalizer**. Những đầu vào đóng băng này nằm trong NPZ; context107 được dựng lại từ observation, không cần archive feature của repo cũ. Việc dựng raw không được dùng để tuyên bố đã tái chọn toàn pipeline từ số0. Toàn bộ original source/artifact ở project bên ngoài Final vẫn được giữ.

## 7. Giới hạn khi chuyển giao

Chỉ6 cụm site EOL, cohort đã tái sử dụng, teacher hồi cứu và các cấu hình upstream thừa kế. Nhiều origin của cùng site không phải mẫu độc lập. Cần kiểm tra thời điểm sẵn có của factor, mask, context và nhật ký sự kiện nếu triển khai thực. Model bàn giao là6 outer folds; chưa có một final production fit cho site mới. Kết quả G0 chưa chứng minh interval có độ rộng hữu dụng hoặc calibration tốt ngoài cohort này.


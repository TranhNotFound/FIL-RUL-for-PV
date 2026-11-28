# Kết quả đã chạy: Recent tham chiếu và Gamma G0

## Bối cảnh chung

Health/rate: Recent ngày15/11/2026, cấu hình `fixed_h26_e4_b0.25`, readout `refit`. RUL/Gamma stable: ngày16/11/2026, stream `recent_reference`, model `point` và `G0`. Không giữ kết quả của các họ bias-correction, student, mixture, ablation hoặc policy được chọn lại.

Outer LOSO trên sáu event-site3/7/8/10/16A/20; mỗi held học heads bằng11 site nguồn trong12 site. Heads dùng hai seed5000/5001, cấu hình theo nguồn đã thừa kế. Gamma G0 được fit từ source OOF, tối đa26 mốc trải toàn lịch sử pre-EOL/site/threshold,5 event-source, cân bằng trọng số site×threshold. Không chỉ fit final52 để tránh chọn cohort calibration bằng proximity thật trong tương lai.

RUL primary: ba ngưỡng90/87,5/85%,13 mốc/site/threshold trong52 tuần trước EOL, stride4 tuần. Mỗi model234 dòng, tổng468 dòng. EOL là first-of13 teacher weeks dưới ngưỡng. Teacher là proxy hồi cứu, không phải physical failure truth.

## Các bảng và phạm vi chấm

| File | Nội dung / đơn vị | Cách dùng |
|---|---|---|
| `health_rate.csv` |1078 origin phát hành; H/r native, H/r corrected, teacher và sai số | Đọc cùng các cờ support; không lấy toàn bộ mean làm MAE primary RUL |
| `health_rate_summary.csv` | Health MAE và future52-rate MAE theo site trên support hợp lệ | Health: C≤E85; rate: C+52≤E85 và teacher hữu hạn |
| `rul_predictions.csv` |468 dòng point/G0, key site/C/threshold/model; T, pred, AE, CRPS, coverage90, width90, quantile | File chi tiết chuẩn để đối chiếu từng prediction |
| `rul_summary.csv` | Mean234 dòng/model | Các site×threshold cùng13 dòng nên đây cũng là macro mean18 ô |
| `rul_by_threshold.csv` | Mean78 dòng/model/ngưỡng | Phân biệt hiệu ứng của threshold |
| `rul_by_site_threshold.csv` | Mean13 dòng/ô | Kiểm tra site cụ thể, tránh chỉ đọc mean toàn cục |
| `validation.json` | Kiểm tra refactor/replay | Bằng chứng code mới khớp kết quả cũ |
| `models/{held}/` |4 XGBoost JSON, head_config và gamma_G0.json | Model fit không dùng held site, phục vụ replay |
| `context/run_context.json` | Ngày chạy, protocol và giới hạn | Bối cảnh có thể đọc bằng chương trình |
| `context/source_map.json` | Mapping source gốc → file gọn | Truy nguồn refactor |
| `context/original_environment.json` | Môi trường Gamma stable cũ | Tham khảo tương thích phần mềm |

## Từ điển cột

`C`: số tuần0-based trong NPZ. `date`: nhãn tuần theo giờDarwin. `H_native`, `r_native`: hỗn hợp bank trước XGBoost. `H`, `r`: sau XGBoost. `teacher_health`: q tại C. `teacher_rate52`: hệ số tuyến tính anchored tại q(C), fit quỹ đạo52 tuần tiếp theo, cùng target của đầu rate. Các cột sai số health/rate có đơn vị điểm phần trăm và điểm phần trăm/52 tuần. Giá trị teacher ở đây dùng cho chấm/training, không làm inference feature.

Trong RUL: `T` là true proxy RUL, `pred` là point hoặc medianG0; `AE=abs(pred-T)`; `bias=pred-T`; `CRPS` theo lưới từng tuần0..1560; `coverage90` kiểm tra T trongq05..q95; `width90=q95-q05`; `winkler90` là interval score; `cdf_at_1560` cho biết mass đã được tích lũy trên support; `q0.05`...`q0.95` là quantile. Cột interval của model điểm để trống, không điền interval giả.

## Diễn giải

Recent điểm MAE17,2846 tuần. GammaG0 MAE17,2844 nhưng CRPS35,9912, coverage100%, width420,4634 tuần: median hầu như không đổi, interval rất rộng. Coverage100% không có nghĩa mô hình đã calibrated tốt; cần đọc cùng width và CRPS. Không so mean health/rate toàn record với234 final-year RUL origins như cùng cohort. Các origin sau EOL được giữ để minh bạch luồng phát hành, nhưng không thuộc support chấm health/rate chính.

`recomputed/` hoặc `retrained/` chỉ xuất hiện khi người nhận chạy code; đó là kết quả mới, tách khỏi các bảng bàn giao ở trên.

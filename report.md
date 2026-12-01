# Báo cáo Thực nghiệm Day 17 · MLP, CNN và Cải tiến Kiến trúc

**Cấu hình đề xuất:** `model = cnn`, `config = w8-flatten-aug2` (CNN gốc thêm `random_shift` với `max_px = 2`).  
**Thiết lập chung:** MNIST (`n_train = 55,000`, `val = 5,000`, `test = 10,000`), `epochs = 2`, phần cứng `cpu` (`torch 2.15.0+cpu`). Số liệu trích từ `results.csv`.

---

## 1. So sánh MLP (`raw_mlp`) và CNN (`w8-flatten`) qua 3 seed

| Model (`config`) | Params | `val_acc` (%) | `val_shift4` (%) | `test_acc` (%) | `shift2_acc` (%) | `shift4_acc` (%) | `train_s` (TB) | `p95_ms` (trung vị) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 50,890 | 95.23 ± 0.41 | 27.96 ± 1.01 | 95.83 ± 0.34 | 72.16 ± 0.81 | 29.14 ± 1.05 | 1.2 s | 0.028 ms |
| `cnn` (`w8-flatten`) | 9,098 | **98.09 ± 0.12** | **60.33 ± 1.40** | **98.47 ± 0.11** | **95.29 ± 0.66** | **62.82 ± 1.45** | 28.0 s | 1.022 ms |

- **Hiệu quả tham số và độ chính xác:** CNN chỉ dùng **9,098 tham số** (ít hơn MLP **5.59 lần** so với 50,890), nhưng đạt `val_acc` cao hơn **2.86 điểm %** (`98.09%` so với `95.23%`) và chịu dịch `val_shift4` cao hơn gấp đôi (`60.33%` so với `27.96%`).
- **Vai trò của dùng chung kernel (weight sharing):** Thay vì gán trọng số riêng cho từng toạ độ pixel như lớp kết nối đầy đủ của MLP, `conv2d` dùng `F.unfold` cắt ảnh thành các ô 3×3 rồi nhân **cùng một bộ kernel** trên mọi vị trí. Nhờ đó mô hình học được đặc trưng cục bộ (cạnh, nét cong) bất kể vị trí xuất hiện, giảm mạnh số tham số và ít overfit vào toạ độ cố định, đổi lại thời gian train và độ trễ CPU cao hơn do thao tác `unfold` + nhiều phép tính hơn trên các bản đồ đặc trưng.

---

## 2. Thử nghiệm xáo pixel (`--permute`) ở seed 0

| Model (`config`) | `val_acc` thường (%) | `val_acc` xáo pixel (%) | Chênh lệch val | `test_acc` thường (%) | `test_acc` xáo pixel (%) |
|---|---:|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 94.82 | 95.28 | +0.46 điểm % | 95.52 | 95.86 |
| `cnn` (`w8-flatten`) | 98.18 | **94.56** | **-3.62 điểm %** | 98.48 | **94.92** |

- **Ảnh hưởng của vị trí tương đối giữa các pixel:** Khi xáo cố định 784 pixel cho toàn bộ ảnh train/val/test, `raw_mlp` hầu như không suy giảm (vì MLP coi ảnh là vector 784 chiều phẳng, mỗi cặp pixel–hidden có trọng số độc lập nên không dựa vào lân cận 2D). Ngược lại, `cnn` tụt mạnh từ `98.18%` xuống `94.56%` trên val (thậm chí thấp hơn cả MLP) vì bộ lọc 3×3 và MaxPool 2×2 giả định các pixel nằm cạnh nhau trong lưới 2D có liên hệ không gian; khi trật tự không gian bị phá vỡ, weight sharing mất ý nghĩa trích xuất nét cục bộ.

---

## 3. Thử nghiệm cải tiến ở Bước 3 (seed 0) và so sánh kiến trúc khác

Ngưỡng lọc theo đề bài trên tập validation ở seed 0: CNN gốc có `val_acc = 98.18%`, nên các cấu hình hợp lệ phải giữ `val_acc >= 98.18% - 0.50% = 97.68%` (tuyệt đối không dùng `test_acc` để chọn).

| Model (`config`) | Thay đổi | Params | `val_acc` (%) | `val_shift4` (%) | `p95_ms` | `train_s` | Đạt ngưỡng val? |
|---|---|---:|---:|---:|---:|---:|:---:|
| `cnn` (`w8-flatten`) | Baseline | 9,098 | 98.18 | 61.40 | 0.229 ms | 16.7 s | – |
| `cnn` (`w8-flatten-aug2`) | `--augment 2` | 9,098 | 98.02 | **90.94** | 0.276 ms | 18.6 s | **Đạt** (-0.16 điểm %) |
| `cnn` (`w8-flatten-bn`) | `--bn` | 9,146 | **98.16** | 64.16 | 1.900 ms | 50.4 s | Đạt (-0.02 điểm %) |
| `lstm` (`default`) | Kiến trúc hồi quy | 24,714 | 96.98 | 49.82 | 0.772 ms | 19.4 s | Không đạt (-1.20 điểm %) |

- **So sánh và đánh đổi với kiến trúc khác (`lstm`):** `lstm` đọc ảnh tuần tự 28 hàng × 28 pixel, có **24,714 tham số** (nhiều gấp ~2.7 lần CNN gốc) nhưng không có thiên kiến không gian 2D theo chiều dọc/cục bộ như kernel 3×3. Sau 2 epoch, `lstm` chỉ đạt `val_acc = 96.98%` (không đạt ngưỡng lọc) và `val_shift4 = 49.82%` (kém hơn cả CNN gốc `61.40%`).
- **Lựa chọn:** Trong hai cấu hình đạt ngưỡng `val_acc`, `cnn` (`w8-flatten-aug2`) đạt `val_shift4 = 90.94%`, vượt trội rõ rệt so với `w8-flatten-bn` (`64.16%`) và không tăng số tham số.

---

## 4. Kết quả cấu hình đã chọn qua 3 seed và rủi ro thực tế

**Model & config đã chọn:** `cnn` (`w8-flatten-aug2`). Lý do: đáp ứng ngưỡng `val_acc` (`98.02% >= 97.68%` ở seed 0) và cho `val_shift4` cao nhất (`90.94%`).

| Model (`config`) | `val_acc` (%) | `val_shift4` (%) | `test_acc` (%) | `shift2_acc` (%) | `shift4_acc` (%) | `train_s` (TB) | `p95_ms` (trung vị) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn` (`w8-flatten`, gốc) | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 ± 0.66 | 62.82 ± 1.45 | 28.0 s | 1.022 ms |
| `cnn` (`w8-flatten-aug2`, chọn) | 97.91 ± 0.10 | **90.11 ± 0.74** | **98.50 ± 0.08** | **97.73 ± 0.09** | **91.05 ± 0.60** | 31.4 s | 0.947 ms |

- **Đánh giá trên tập test (3 seed):** `cnn` (`w8-flatten-aug2`) giữ nguyên độ chính xác ảnh gốc (`test_acc = 98.50 ± 0.08%` so với `98.47 ± 0.11%`), đồng thời nâng `shift2_acc` từ `95.29 ± 0.66%` lên `97.73 ± 0.09%` và nhảy vọt `shift4_acc` từ `62.82 ± 1.45%` lên **`91.05 ± 0.60%`** (+28.23 điểm %) mà không tăng tham số hay độ trễ suy luận.
- **Một rủi ro khi triển khai thực tế:** Dữ liệu huấn luyện chỉ dịch ngẫu nhiên trong phạm vi `±2` pixel với nền sạch đồng nhất và chữ số thẳng chuẩn MNIST. Khi áp dụng thực tế (camera/scan), nếu chữ số bị dịch lệch lớn hơn (`>= 4–6` pixel — `shift4_acc` vẫn còn ~9% lỗi), xoay nghiêng, thay đổi tỉ lệ, hoặc có nhiễu nền/độ tương phản khác MNIST, lớp `flatten` ở đầu ra vẫn gắn cứng đặc trưng với vị trí 7×7 nên độ chính xác sẽ suy giảm mạnh; cần kết hợp thêm căn giữa (bounding-box centering) hoặc Global Average Pooling và augmentation đa dạng hơn (xoay, co giãn, nhiễu nền).

---

## 5. Bonus · Diffusion (`TinyUNet` + Self-Attention trên MNIST)

**Thiết lập thực nghiệm:** `TinyUNet` (**349,633 tham số**, dùng `SelfAttention` tự viết tại nút thắt 7×7), lịch nhiễu tuyến tính `T = 200`, huấn luyện `epochs = 3` trên `n_train = 55,000` ảnh (`seed = 0`) bằng `cuda` (NVIDIA GeForce RTX 2050, `torch 2.6.0+cu124`). Tổng thời gian huấn luyện `train_s = 117.8 s` (loss giảm từ `0.1315` ở epoch 1 xuống `0.0420` ở epoch 2 và `0.0364` ở epoch 3). Lấy mẫu batch `64` ảnh bằng `sample_ddim` (`sampler = ddim_eta1`). Số liệu trích từ `diffusion.csv`.

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian / lần gọi (`ms_per_call`) | Tăng tốc so với 200 bước | Ảnh mẫu & chất lượng trực quan |
|---:|---:|---:|---:|---|
| `200` | 3.14 s | 15.7 ms | 1.0× | [`samples_200.png`](samples_200.png): nền đen sạch, nét chữ trắng sắc nét và rõ ràng nhất; nhiều chữ số nhận diện được (0, 1, 2, 3, 4, 6, 7, 9), vẫn còn một số mẫu méo hình do chỉ train 3 epoch với mạng nhỏ. |
| `20` | 0.26 s | 12.9 ms | ~12.1× | [`samples_20.png`](samples_20.png): nền vẫn sạch và nét giữ độ sắc khá tốt gần tương đương 200 bước, nhưng tỉ lệ chữ số gãy nét/biến dạng tăng nhẹ. |
| `5` | **0.07 s** | 14.6 ms | **~44.9×** | [`samples_5.png`](samples_5.png): sinh cực nhanh nhưng bước nhảy quá lớn khiến nét bị nhòe, kéo vệt xám/bóng mờ quanh viền và nhiều mẫu chồng chéo khó đọc. |

- **Quan hệ tuyến tính giữa số bước và độ trễ:** Thời gian mỗi lần gọi mạng (`ms_per_call`) gần như không đổi quanh mức `12.9–15.7 ms`, nên tổng thời gian sinh 64 ảnh (`3.14 s → 0.26 s → 0.07 s`) tỉ lệ tuyến tính với `network_calls` vì mỗi bước khử nhiễu đều phải chạy một lượt forward toàn bộ `TinyUNet`.
- **Đánh đổi tốc độ – chất lượng:** Giảm từ `200` xuống `20` bước rút ngắn thời gian sinh ảnh hơn 12 lần mà chất lượng chữ số vẫn giữ được phần lớn cấu trúc rõ ràng; ngược lại giảm quá sâu xuống `5` bước đánh đổi quá lớn về độ sắc nét và tính mạch lạc của nét chữ.

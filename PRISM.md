# YOLO11-Prism trên GPU và Kaggle

Chạy từ thư mục gốc của fork. Dùng Python 3.10 trở lên với PyTorch và torchvision tương thích CUDA. Không cài đè bằng ultralytics từ PyPI. File train.py cũ vẫn dùng cấu hình riêng. Quy trình dưới đây sử dụng train_prism.py.

## Chạy trên Kaggle

1. Để chuyển từ repo này sang Kaggle, chạy `python -m prism_study.build_kaggle` sau khi cài các phụ thuộc của dự án. Gói prism_kaggle.zip chứa mã, 17 YAML nghiên cứu, dữ liệu ảnh và nhãn, thop, einops và timm. Không có các trọng số .pt hay archive.zip cũ. Dùng gói này làm đầu vào riêng tư. Có thể dùng bản sao repo có đủ ảnh và nhãn thay thế nếu môi trường đã có các thư viện trong requirements-prism.txt.
2. Import notebook [Prism_Kaggle.ipynb](Prism_Kaggle.ipynb), gắn đầu vào và bật một GPU. Notebook chạy từ bản sao có quyền ghi trong /tmp/prism_job. Không cần truy cập GitHub để chạy gói đã tạo. Môi trường cần có các thư viện nền như PyTorch, torchvision, OpenCV, huggingface-hub, PyYAML, matplotlib và pandas.
3. Chạy kiểm tra và smoke trước. Notebook mặc định chưa bật huấn luyện đầy đủ. Đặt TRAIN = True và chọn seed khi đã sẵn sàng. Không cần hoàn thành cả 45 lượt trong một phiên.
4. Giữ toàn bộ /kaggle/working/prism_runs làm output trước khi kết thúc phiên. Để tiếp tục, gắn bản output đã lưu của chính bạn, đặt PREVIOUS thành đường dẫn thư mục prism_runs đó trước khi chạy lại. Không dùng checkpoint không rõ nguồn gốc. Chỉ các tệp đã lưu thành công mới khôi phục được.

## Lệnh từ thư mục gốc

```bash
python train_prism.py --all17 --check-only
python train_prism.py --smoke
python train_prism.py --upgrades --seeds 42 43 44
```

| Tùy chọn | Cấu hình | Lượt với 3 seed |
|---|---|---:|
| --upgrades | yolo11n, full, stable, centered, stable-centered | 15 |
| --paper hoặc --all-models | 15 model ban đầu, không có centered và stable-centered | 45 |
| --all17 | Toàn bộ model, kể cả hai biến thể FASR | 51 |
| --models full wo-HP se se4 eca cbam | So sánh high-pass và attention | 18 |

Nếu chạy nhiều nhóm, dùng cùng output cho cùng giao thức. Lượt đã có completed.json và best.pt được bỏ qua. Báo cáo cộng dồn mọi lượt hoàn tất trong output đó. Mặc định là nhóm upgrades, seed 42, một GPU CUDA, chạy tuần tự. --smoke mặc định chỉ chạy stable-centered trong 2 epoch với 8 ảnh train và 8 ảnh validation, kết quả nằm riêng. --amp dùng đầu ra riêng và kiểm tra suy luận AMP bằng chính detector khởi tạo cục bộ. Kiểm tra này không đảm bảo gradient hữu hạn khi train. FP32 là cấu hình chính, TF32 tắt, AdamW lr0=0.01, batch 8, 640 px, 250 epoch, patience 50, train từ đầu.

Ví dụ ngắt có kiểm soát rồi tiếp tục cùng GPU và đường dẫn. Bỏ tùy chọn dừng ở lần sau.

```bash
python train_prism.py --models full --seeds 42 --stop-after-epoch 30
python train_prism.py --models full --seeds 42
```

Mặc định output là runs/prism hoặc /kaggle/working/prism_runs. Dùng --output để chọn thư mục khác. Không chạy hai tiến trình cùng ghi vào một thư mục. Giữ nguyên phiên bản mã, dữ liệu, đường dẫn, workers và precision khi tiếp tục. Fork lưu EMA và trạng thái optimizer ở độ chính xác giảm, không bảo đảm giống từng bit với lượt chạy liên tục. Khi thay đổi mã hoặc dữ liệu, dùng output mới.

Kiểm tra per_seed.csv và summary.csv. Điểm được lấy từ validation cuối của best.pt, theo phần trăm. Cột sd_pp là độ lệch chuẩn mẫu theo điểm phần trăm, để trống nếu chỉ có một seed. Chỉ báo cáo đủ ba seed khi n=3. Khi không có true positive, callback đặt lại metric box để tránh lấy số liệu epoch trước. Không dùng kết quả smoke để báo cáo độ chính xác.

## Dữ liệu và thiết kế

Nguồn [Tanpa Augmentasi v1](https://universe.roboflow.com/test-n78xb/tanpa-augmentasi-qfo3c/dataset/1), ghi CC BY 4.0 trong data.yaml. Dữ liệu gốc có 823/233/119 ảnh. Đối sánh SIFT và RANSAC trên bản local phát hiện 115 cặp ảnh cùng nguồn giữa các tập. Có 30 ảnh validation và 14 ảnh test trùng nguồn với train. Chạy `python -m prism_study.audit_split` để tạo spatial_matches.csv. Bộ lọc của runner ưu tiên train, rồi validation, rồi test theo tiền tố trước .rf., giữ 823/203/104 ảnh và 9 lớp. Không đổi ảnh hoặc nhãn gốc. Đây là kiểm soát theo tên nguồn, chưa xác minh độc lập theo bệnh nhân. Có 515/823 ảnh train không có nhãn Eritrosit. Nên kiểm tra quy tắc gán nhãn trước khi diễn giải kết quả. Sau lọc chỉ có 7 đối tượng Basofil trên validation. Chưa được so sánh trực tiếp kết quả mới với bảng cũ dùng split khác. Giữ test để đánh giá sau khi chốt mô hình.

Các YAML trong [study](ultralytics/cfg/models/11/yolo11-Prism/study) cố định scale n, 9 lớp. baseline là khung Prism dùng DWConv thường, yolo11n là đối chứng YOLO. wo-HP chỉ bỏ phép trừ trung bình cục bộ trong DFDC, vẫn giữ high-pass của FASR. SE và CBAM dùng r=16, SE4 dùng r=4. ECA dùng kernel thích ứng. stable tính tỉ số RMS(u)/mean(u) với u=sqrt(x²+1e-6) và moment FP32 cho đầu vào FP16/BF16. centered dùng hệ số 0,5 + sigmoid(A) ở cả bốn FASR. stable-centered kết hợp hai thay đổi. Các cải tiến chưa được xác nhận tăng mAP qua huấn luyện đầy đủ.

## Kiểm tra kỹ thuật bổ sung

```bash
python -m prism_study.check
python -m prism_study.audit_checks
python -m prism_study.probe_amp
python -m prism_study.audit_real full stable centered stable-centered yolo11n
```

Hai lệnh cuối cần CUDA. Các công cụ kiểm tra trực tiếp cần cài thư viện trong requirements-prism.txt ở môi trường Python. Không commit thư mục runs, tệp .pt, .cache, danh sách đường dẫn tự sinh hay gói ZIP. Các tệp đã được Git theo dõi từ trước không tự biến mất khi bổ sung .gitignore.

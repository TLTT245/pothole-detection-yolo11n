# Hiệu năng toàn hệ thống trên CPU (tự động tạo)

Máy: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz, 2 nhân / 4 luồng, RAM 15.9 GB; Windows 10; Python 3.12.0, Ultralytics 8.4.178.
Video Vidtest2.mp4: 720×1280, 30 khung/s, 488 khung (16.3 s). Mô hình yolo11n_TN4_1_s2026.pt. Toàn bộ quy trình của app (lọc khung, YOLO, BoT-SORT, ghi nhận, ghi video); trung bình 2 lần chạy.

| Backend | imgsz | Khung/giây | Nhanh hơn thời gian thực? | CPU trung bình | CPU cao nhất | RAM cao nhất (MB) |
|---|---|---|---|---|---|---|
| PyTorch | 640 | 4,1 | không (14% tốc độ video) | 39% | 76% | 453 |
| PyTorch | 480 | 5,0 | không (16% tốc độ video) | 42% | 75% | 444 |
| OpenVINO | 640 | 4,2 | không (14% tốc độ video) | 57% | 92% | 498 |

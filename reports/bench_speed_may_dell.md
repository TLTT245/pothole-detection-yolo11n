# Tốc độ suy luận trên CPU (tự động tạo)

Máy: Intel64 Family 6 Model 142 Stepping 9, GenuineIntel; Python 3.12.0, Ultralytics 8.4.178, PyTorch 2.14.1+cpu. Mô hình yolo11n_TN4_1_s2026.pt; video Vidtest2.mp4 (720×1280), 300 khung liên tiếp sau 10 khung khởi động; chỉ tính thời gian model.predict() (tiền xử lý + suy luận + NMS), ngưỡng 0,3.

## Thời gian xử lý mỗi khung hình

| Backend | imgsz | Số khung | Trung bình (ms) | Trung vị (ms) | P95 (ms) | Khung/giây (theo trung bình) |
|---|---|---|---|---|---|---|
| PyTorch (CPU) | 480 | 300 | 66,2 | 65,4 | 82,7 | 15,1 |
| OpenVINO (CPU) | 480 | 300 | 72,2 | 71,3 | 79,9 | 13,8 |
| PyTorch (CPU) | 640 | 300 | 92,2 | 85,9 | 121,5 | 10,8 |
| OpenVINO (CPU) | 640 | 300 | 176,6 | 170,3 | 231,9 | 5,7 |

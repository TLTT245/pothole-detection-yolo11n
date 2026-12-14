# Tốc độ suy luận trên CPU (tự động tạo)

Máy: Intel64 Family 6 Model 142 Stepping 9, GenuineIntel; Python 3.12.0, Ultralytics 8.4.178, PyTorch 2.14.1+cpu. Mô hình yolo11n_TN4_1_s2026.pt; video Vidtest1.mp4 (720×1280), 600 khung liên tiếp sau 10 khung khởi động; chỉ tính thời gian model.predict() (tiền xử lý + suy luận + NMS), ngưỡng 0,3.

## Thời gian xử lý mỗi khung hình

| Backend | imgsz | Số khung | Trung bình (ms) | Trung vị (ms) | P95 (ms) | Khung/giây (theo trung bình) |
|---|---|---|---|---|---|---|
| PyTorch (CPU) | 480 | 600 | 72,8 | 70,2 | 89,1 | 13,7 |
| OpenVINO (CPU) | 480 | 600 | 218,8 | 214,9 | 254,3 | 4,6 |
| PyTorch (CPU) | 640 | 600 | 179,3 | 170,8 | 215,1 | 5,6 |
| OpenVINO (CPU) | 640 | 600 | 458,5 | 434,5 | 697,0 | 2,2 |

# Kết quả TN5 (trung bình ± độ lệch chuẩn qua 3 seed, %)

Cấu hình được chọn theo tập kiểm định: **TN5_0** (mô hình demo: seed 2026).

- TN5_1: {"train_images_total": 1026, "train_images_tn4_1": 914, "train_images_tn5": 112, "train_background_images": 216, "val_images": 128, "background_ratio": 0.211}
- TN5_2: {"train_images_total": 1128, "train_images_tn4_1": 914, "train_images_tn5": 214, "train_background_images": 318, "val_images": 128, "tn5_negative_originals_used": 34, "tn5_negative_originals_available": 34, "background_ratio": 0.282}

## Kiểm định (dùng để chọn)

| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Ảnh nền báo nhầm |
|---|---|---|---|---|---|---|
| TN5_0 | 80,3 ± 0,1 | 55,5 ± 1,6 | 65,6 ± 1,1 | 66,0 ± 1,2 | 36,8 ± 0,4 | 3,0/44 |
| TN5_1 | 78,6 ± 1,8 | 53,9 ± 0,9 | 63,9 ± 0,4 | 63,9 ± 1,3 | 36,9 ± 1,6 | 4,7/44 |
| TN5_2 | 80,0 ± 5,4 | 52,3 ± 1,1 | 63,2 ± 2,5 | 64,4 ± 1,7 | 35,3 ± 1,8 | 1,7/44 |

## Test cũ 80 ảnh (như bài báo)

| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Ảnh nền báo nhầm |
|---|---|---|---|---|---|---|
| TN5_0 | 81,6 ± 0,7 | 65,6 ± 1,6 | 72,7 ± 1,0 | 75,0 ± 1,5 | 44,3 ± 2,5 | 1,0/24 |
| TN5_1 | 83,2 ± 0,3 | 64,3 ± 1,2 | 72,5 ± 0,7 | 75,7 ± 0,7 | 44,2 ± 1,4 | 1,0/24 |
| TN5_2 | 78,5 ± 5,8 | 59,4 ± 2,1 | 67,6 ± 3,4 | 70,4 ± 5,4 | 38,6 ± 6,0 | 0,3/24 |

## Test thực địa TN4

| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Ảnh nền báo nhầm |
|---|---|---|---|---|---|---|
| TN5_0 | 31,8 ± 4,9 | 35,6 ± 3,8 | 33,4 ± 3,6 | 24,4 ± 3,3 | 6,5 ± 1,0 | 4,3/12 |
| TN5_1 | 23,5 ± 3,3 | 24,4 ± 3,8 | 23,6 ± 0,6 | 24,4 ± 3,3 | 8,1 ± 1,2 | 4,3/12 |
| TN5_2 | 26,9 ± 4,1 | 20,0 ± 6,7 | 22,8 ± 5,6 | 13,2 ± 1,7 | 4,4 ± 0,9 | 3,7/12 |

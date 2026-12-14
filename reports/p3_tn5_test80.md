# Phân tích theo kích thước và điều kiện ảnh (tự động tạo)

Ngưỡng confidence 0.5, IoU ≥ 0.5. Kích thước = diện tích hộp / diện tích ảnh; ngưỡng chia nhóm cố định từ 854 ổ gà (tertiles of ground-truth box areas, fixed before looking at any model result).

## Theo kích thước ổ gà

Recall = số ổ gà (nhãn) của nhóm được tìm thấy; Precision = trong các hộp dự đoán có kích thước thuộc nhóm, tỷ lệ hộp đúng.

| Mô hình | Nhóm | Diện tích | Ổ gà | Tìm thấy | Recall | Hộp dự đoán | Precision |
|---|---|---|---|---|---|---|---|
| TN5_0 | nhỏ | 0,00–0,45% | 34 | 21 | 61,8 | 31 | 80,6 |
| TN5_0 | vừa | 0,45–1,79% | 49 | 30 | 61,2 | 30 | 83,3 |
| TN5_0 | lớn | 1,79–100,00% | 45 | 31 | 68,9 | 39 | 82,1 |
| TN5_1 | nhỏ | 0,00–0,45% | 34 | 21 | 61,8 | 25 | 96,0 |
| TN5_1 | vừa | 0,45–1,79% | 49 | 33 | 67,3 | 38 | 81,6 |
| TN5_1 | lớn | 1,79–100,00% | 45 | 30 | 66,7 | 38 | 76,3 |
| TN5_2 | nhỏ | 0,00–0,45% | 34 | 18 | 52,9 | 25 | 80,0 |
| TN5_2 | vừa | 0,45–1,79% | 49 | 29 | 59,2 | 37 | 75,7 |
| TN5_2 | lớn | 1,79–100,00% | 45 | 31 | 68,9 | 36 | 83,3 |

## Theo điều kiện ảnh

Một ảnh có thể mang nhiều nhãn điều kiện (được tính ở mỗi nhóm). '*' = toàn bộ ảnh.

| Mô hình | Điều kiện | Ảnh | Ổ gà | Recall | Precision | Ảnh nền | Ảnh nền báo nhầm |
|---|---|---|---|---|---|---|---|
| TN5_0 | * (tất cả) | 80 | 128 | 64,1 | 82,0 | 24 | 0 |
| TN5_0 | khô, rõ (không gắn nhãn) | 15 | 25 | 52,0 | 72,2 | 0 | 0 |
| TN5_0 | mặt đường ướt | 12 | 46 | 73,9 | 81,0 | 0 | 0 |
| TN5_0 | có vũng nước | 11 | 51 | 76,5 | 86,7 | 0 | 0 |
| TN5_0 | ổ gà đọng nước | 29 | 86 | 75,6 | 85,5 | 0 | 0 |
| TN5_0 | nhòe / rung | 29 | 15 | 46,7 | 87,5 | 21 | 0 |
| TN5_0 | thiếu sáng | 7 | 9 | 33,3 | 75,0 | 0 | 0 |
| TN5_0 | ảnh báo chí / mạng xã hội | 33 | 32 | 62,5 | 80,0 | 24 | 0 |
| TN5_0 | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 75,6 | 86,1 | 0 | 0 |
| TN5_1 | * (tất cả) | 80 | 128 | 65,6 | 83,2 | 24 | 1 |
| TN5_1 | khô, rõ (không gắn nhãn) | 15 | 25 | 56,0 | 77,8 | 0 | 0 |
| TN5_1 | mặt đường ướt | 12 | 46 | 71,7 | 86,8 | 0 | 0 |
| TN5_1 | có vũng nước | 11 | 51 | 76,5 | 90,7 | 0 | 0 |
| TN5_1 | ổ gà đọng nước | 29 | 86 | 72,1 | 84,9 | 0 | 0 |
| TN5_1 | nhòe / rung | 29 | 15 | 60,0 | 81,8 | 21 | 1 |
| TN5_1 | thiếu sáng | 7 | 9 | 55,6 | 100,0 | 0 | 0 |
| TN5_1 | ảnh báo chí / mạng xã hội | 33 | 32 | 65,6 | 77,8 | 24 | 1 |
| TN5_1 | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 72,2 | 85,5 | 0 | 0 |
| TN5_2 | * (tất cả) | 80 | 128 | 60,9 | 79,6 | 24 | 0 |
| TN5_2 | khô, rõ (không gắn nhãn) | 15 | 25 | 52,0 | 68,4 | 0 | 0 |
| TN5_2 | mặt đường ướt | 12 | 46 | 69,6 | 86,5 | 0 | 0 |
| TN5_2 | có vũng nước | 11 | 51 | 72,5 | 88,1 | 0 | 0 |
| TN5_2 | ổ gà đọng nước | 29 | 86 | 66,3 | 83,8 | 0 | 0 |
| TN5_2 | nhòe / rung | 29 | 15 | 66,7 | 83,3 | 21 | 0 |
| TN5_2 | thiếu sáng | 7 | 9 | 55,6 | 100,0 | 0 | 0 |
| TN5_2 | ảnh báo chí / mạng xã hội | 33 | 32 | 68,8 | 81,5 | 24 | 0 |
| TN5_2 | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 67,8 | 83,6 | 0 | 0 |

Số ảnh trong tập đánh giá có trong file điều kiện: 80.

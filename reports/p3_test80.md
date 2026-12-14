# Phân tích theo kích thước và điều kiện ảnh (tự động tạo)

Ngưỡng confidence 0.5, IoU ≥ 0.5. Kích thước = diện tích hộp / diện tích ảnh; ngưỡng chia nhóm cố định từ 854 ổ gà (tertiles of ground-truth box areas, fixed before looking at any model result).

## Theo kích thước ổ gà

Recall = số ổ gà (nhãn) của nhóm được tìm thấy; Precision = trong các hộp dự đoán có kích thước thuộc nhóm, tỷ lệ hộp đúng.

| Mô hình | Nhóm | Diện tích | Ổ gà | Tìm thấy | Recall | Hộp dự đoán | Precision |
|---|---|---|---|---|---|---|---|
| TN2 | nhỏ | 0,00–0,45% | 34 | 20 | 58,8 | 26 | 80,8 |
| TN2 | vừa | 0,45–1,79% | 49 | 27 | 55,1 | 34 | 70,6 |
| TN2 | lớn | 1,79–100,00% | 45 | 33 | 73,3 | 43 | 81,4 |
| TN4_1 | nhỏ | 0,00–0,45% | 34 | 21 | 61,8 | 31 | 80,6 |
| TN4_1 | vừa | 0,45–1,79% | 49 | 30 | 61,2 | 30 | 83,3 |
| TN4_1 | lớn | 1,79–100,00% | 45 | 31 | 68,9 | 39 | 82,1 |
| XL | nhỏ | 0,00–0,45% | 34 | 17 | 50,0 | 22 | 86,4 |
| XL | vừa | 0,45–1,79% | 49 | 27 | 55,1 | 34 | 73,5 |
| XL | lớn | 1,79–100,00% | 45 | 33 | 73,3 | 43 | 76,7 |

## Theo điều kiện ảnh

Một ảnh có thể mang nhiều nhãn điều kiện (được tính ở mỗi nhóm). '*' = toàn bộ ảnh.

| Mô hình | Điều kiện | Ảnh | Ổ gà | Recall | Precision | Ảnh nền | Ảnh nền báo nhầm |
|---|---|---|---|---|---|---|---|
| TN2 | * (tất cả) | 80 | 128 | 62,5 | 77,7 | 24 | 1 |
| TN2 | khô, rõ (không gắn nhãn) | 15 | 25 | 64,0 | 66,7 | 0 | 0 |
| TN2 | mặt đường ướt | 12 | 46 | 56,5 | 86,7 | 0 | 0 |
| TN2 | có vũng nước | 11 | 51 | 66,7 | 85,0 | 0 | 0 |
| TN2 | ổ gà đọng nước | 29 | 86 | 66,3 | 83,8 | 0 | 0 |
| TN2 | nhòe / rung | 29 | 15 | 66,7 | 90,9 | 21 | 0 |
| TN2 | thiếu sáng | 7 | 9 | 33,3 | 75,0 | 0 | 0 |
| TN2 | ảnh báo chí / mạng xã hội | 33 | 32 | 62,5 | 71,4 | 24 | 1 |
| TN2 | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 64,4 | 82,9 | 0 | 0 |
| TN4_1 | * (tất cả) | 80 | 128 | 64,1 | 82,0 | 24 | 0 |
| TN4_1 | khô, rõ (không gắn nhãn) | 15 | 25 | 52,0 | 72,2 | 0 | 0 |
| TN4_1 | mặt đường ướt | 12 | 46 | 73,9 | 81,0 | 0 | 0 |
| TN4_1 | có vũng nước | 11 | 51 | 76,5 | 86,7 | 0 | 0 |
| TN4_1 | ổ gà đọng nước | 29 | 86 | 75,6 | 85,5 | 0 | 0 |
| TN4_1 | nhòe / rung | 29 | 15 | 46,7 | 87,5 | 21 | 0 |
| TN4_1 | thiếu sáng | 7 | 9 | 33,3 | 75,0 | 0 | 0 |
| TN4_1 | ảnh báo chí / mạng xã hội | 33 | 32 | 62,5 | 80,0 | 24 | 0 |
| TN4_1 | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 75,6 | 86,1 | 0 | 0 |
| XL | * (tất cả) | 80 | 128 | 60,2 | 77,8 | 24 | 2 |
| XL | khô, rõ (không gắn nhãn) | 15 | 25 | 40,0 | 58,8 | 0 | 0 |
| XL | mặt đường ướt | 12 | 46 | 63,0 | 80,6 | 0 | 0 |
| XL | có vũng nước | 11 | 51 | 68,6 | 83,3 | 0 | 0 |
| XL | ổ gà đọng nước | 29 | 86 | 65,1 | 84,8 | 0 | 0 |
| XL | nhòe / rung | 29 | 15 | 66,7 | 83,3 | 21 | 1 |
| XL | thiếu sáng | 7 | 9 | 88,9 | 88,9 | 0 | 0 |
| XL | ảnh báo chí / mạng xã hội | 33 | 32 | 46,9 | 71,4 | 24 | 2 |
| XL | có nước (ướt / vũng / ổ gà đọng nước) | 32 | 90 | 65,6 | 84,3 | 0 | 0 |

Số ảnh trong tập đánh giá có trong file điều kiện: 80.

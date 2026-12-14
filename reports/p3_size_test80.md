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

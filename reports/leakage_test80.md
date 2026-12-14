# Kiểm tra rò rỉ của tập kiểm thử 80 ảnh (tự động tạo)

Tập kiểm thử: 80 ảnh thuộc 40 nhóm; so với 368 ảnh Huế còn lại (62 nhóm) và 1285 ảnh công khai. Số nhóm ảnh dùng chung giữa tập kiểm thử và phần còn lại: 0.

## Kết quả so khớp SHA-1 và dHash (64 bit)

| So với | Số ảnh | Cặp trùng SHA-1 | Cặp dHash ≤ 4 | Cặp dHash ≤ 10 | Hamming nhỏ nhất |
|---|---|---|---|---|---|
| Ảnh Huế còn lại (train/val) | 368 | 0 | 0 | 3 | 9 |
| Ảnh công khai | 1285 | 0 | 0 | 6 | 7 |

Các cặp có khoảng cách Hamming ≤ 10 (ảnh kiểm thử – ảnh khác – khoảng cách): hue_0298.jpg – pub_0841.jpg – 7; hue_0298.jpg – hue_0399.jpg – 9; hue_0298.jpg – pub_0036.jpg – 9; hue_0298.jpg – pub_0872.jpg – 9; hue_0298.jpg – pub_0873.jpg – 9; hue_0124.jpg – hue_0353.jpg – 10; hue_0298.jpg – hue_0321.jpg – 10; hue_0298.jpg – pub_0034.jpg – 10; hue_0322.jpg – pub_0244.jpg – 10.

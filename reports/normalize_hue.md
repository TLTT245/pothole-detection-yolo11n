# Normalize report – hue

## Kết quả sau chuẩn hóa

| Hạng mục | Số lượng |
|---|---|
| Tổng ảnh giữ lại | **448** |
| Ảnh có ổ gà | 321 |
| Ảnh không có ổ gà (ảnh nền) | 127 |
| Tổng số ổ gà (bounding box) | 854 |
| Ảnh bị loại | 40 (chi tiết: removed.csv) |

## Lý do loại

- file trùng hệt (SHA-1): 35
- cùng một ảnh đã có ở nguồn trước: 5

## Từng nguồn đầu vào

| Nguồn | Tìm thấy | Hợp lệ | Bị loại | Có ổ gà | Nền | Box | Cặp gần trùng | Có vẻ đã tăng cường |
|---|---|---|---|---|---|---|---|---|
| `<data>/pothole detection/hue_goc` | 408 | 408 | 0 | 281 | 127 | 715 | 1 | False |
| `<data>/Rebuild-Project/Hue/test` | 80 | 80 | 0 | 74 | 6 | 270 | 1 | False |

## Ảnh giữ lại theo nguồn:split gốc

- src0:train: 286
- src0:valid: 82
- src0:test: 40
- src1:: 40

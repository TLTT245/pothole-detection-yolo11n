# Kiểm thử bộ lọc khung hình bằng lỗi nhân tạo (tự động tạo)

Video: Vidtest1.mp4, Vidtest2.mp4, Vidtest3.mp4, Vidtest4.mp4; làm hỏng 1/10 khung (sau 30 khung đầu), luân phiên 5 loại lỗi. Tham số bộ lọc mặc định của app.

| Loại khung | Số khung | Bị bộ lọc bỏ | Tỷ lệ bỏ |
|---|---|---|---|
| Nhòe chuyển động, nhân 9 px | 59 | 41 | 69,5% |
| Rung: dịch 5% chiều rộng | 58 | 7 | 12,1% |
| Nhòe chuyển động, nhân 15 px | 58 | 56 | 96,6% |
| Rung: dịch 10% chiều rộng | 58 | 58 | 100,0% |
| Nhòe chuyển động, nhân 25 px | 55 | 55 | 100,0% |
| Khung sạch (bỏ nhầm) | 2584 | 5 | 0,2% |
| Khung sạch ngay sau khung bị dịch | 116 | 59 | 50,9% |
| Video gốc, không làm hỏng | 2988 | 6 | 0,2% |

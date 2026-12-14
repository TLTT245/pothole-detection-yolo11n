# Đánh giá ghi nhận ổ gà trên video (tự động tạo)

Đáp án: data/video_gt.csv. Sự kiện khớp ổ gà khi THỜI ĐIỂM GHI (lúc độ tin cậy cao nhất) nằm trong khoảng nhìn thấy ổ gà (nới ±0.5 s). Vùng 'không chắc' không tính vào recall; sự kiện chỉ khớp vùng này được bỏ qua và không tính vào precision.

## Tổng hợp theo mô hình

| Mô hình | Số video | Phút video | Ổ gà đáp án | Tìm thấy | Recall | Sự kiện | Bỏ qua | Báo nhầm | Báo nhầm/phút | Ghi trùng | Precision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11n_TN2_s2026 | 5 | 1,84 | 8 | 6 | 75,0 | 24 | 1 | 16 | 8,68 | 1 | 30,4 |
| yolo11n_TN4_1_s2026 | 5 | 1,84 | 8 | 4 | 50,0 | 12 | 1 | 6 | 3,25 | 1 | 45,5 |

## Từng phiên

| Phiên | Video | Mô hình | Tham số | Ổ gà đáp án (+ không chắc) | Sự kiện | Tìm thấy | Recall | Bỏ qua | Báo nhầm | Báo nhầm/phút | Ghi trùng | Precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eval_Cam_test1_TN2_s2026 | Cam_test1.mp4 | yolo11n_TN2_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 0 (+1) | 3 | 0 | – | 0 | 3 | 16,36 | 0 | 0,0 |
| eval_Cam_test1_TN4_1_s2026 | Cam_test1.mp4 | yolo11n_TN4_1_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 0 (+1) | 4 | 0 | – | 0 | 4 | 21,82 | 0 | 0,0 |
| eval_Vidtest1_TN2_s2026 | Vidtest1.mp4 | yolo11n_TN2_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 5 (+2) | 11 | 4 | 80,0 | 0 | 6 | 6,70 | 1 | 45,5 |
| eval_Vidtest1_TN4_1_s2026 | Vidtest1.mp4 | yolo11n_TN4_1_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 5 (+2) | 3 | 2 | 40,0 | 0 | 0 | 0,00 | 1 | 100,0 |
| eval_Vidtest2_TN2_s2026 | Vidtest2.mp4 | yolo11n_TN2_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+2) | 3 | 1 | 100,0 | 0 | 2 | 7,38 | 0 | 33,3 |
| eval_Vidtest2_TN4_1_s2026 | Vidtest2.mp4 | yolo11n_TN4_1_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+2) | 1 | 1 | 100,0 | 0 | 0 | 0,00 | 0 | 100,0 |
| eval_Vidtest3_TN2_s2026 | Vidtest3.mp4 | yolo11n_TN2_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+2) | 6 | 1 | 100,0 | 1 | 4 | 12,65 | 0 | 20,0 |
| eval_Vidtest3_TN4_1_s2026 | Vidtest3.mp4 | yolo11n_TN4_1_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+2) | 4 | 1 | 100,0 | 1 | 2 | 6,33 | 0 | 33,3 |
| eval_Vidtest4_TN2_s2026 | Vidtest4.mp4 | yolo11n_TN2_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+0) | 1 | 0 | 0,0 | 0 | 1 | 5,66 | 0 | 0,0 |
| eval_Vidtest4_TN4_1_s2026 | Vidtest4.mp4 | yolo11n_TN4_1_s2026 | hits≥5, dur≥0.3s, conf̄≥0.4 | 1 (+0) | 0 | 0 | 0,0 | 0 | 0 | 0,00 | 0 | – |

## Chi tiết từng sự kiện

| Phiên | Sự kiện | Từ (s) | Đến (s) | Thời điểm ghi (s) | conf cao nhất | Kết quả |
|---|---|---|---|---|---|---|
| eval_Cam_test1_TN2_s2026 | P0001 | 0.0 | 0.77 | 0.7 | 0.915 | báo nhầm |
| eval_Cam_test1_TN2_s2026 | P0002 | 5.1 | 5.83 | 5.67 | 0.792 | báo nhầm |
| eval_Cam_test1_TN2_s2026 | P0003 | 7.4 | 8.5 | 7.87 | 0.875 | báo nhầm |
| eval_Cam_test1_TN4_1_s2026 | P0001 | 0.0 | 0.77 | 0.27 | 0.86 | báo nhầm |
| eval_Cam_test1_TN4_1_s2026 | P0002 | 3.97 | 4.53 | 4.07 | 0.722 | báo nhầm |
| eval_Cam_test1_TN4_1_s2026 | P0003 | 4.93 | 5.9 | 5.4 | 0.741 | báo nhầm |
| eval_Cam_test1_TN4_1_s2026 | P0004 | 7.37 | 8.43 | 8.0 | 0.826 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0001 | 3.2 | 3.57 | 3.57 | 0.807 | đúng #1 |
| eval_Vidtest1_TN2_s2026 | P0002 | 7.4 | 8.03 | 7.43 | 0.693 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0003 | 17.1 | 20.13 | 18.17 | 0.791 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0004 | 20.6 | 21.37 | 21.37 | 0.899 | đúng #2 |
| eval_Vidtest1_TN2_s2026 | P0005 | 23.4 | 29.47 | 28.17 | 0.786 | đúng #5 |
| eval_Vidtest1_TN2_s2026 | P0006 | 30.4 | 33.33 | 30.63 | 0.754 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0007 | 34.23 | 43.0 | 37.63 | 0.809 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0008 | 46.13 | 49.43 | 47.97 | 0.794 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | P0009 | 49.37 | 50.23 | 49.93 | 0.911 | đúng #6 |
| eval_Vidtest1_TN2_s2026 | P0010 | 49.7 | 51.23 | 51.03 | 0.876 | trùng #6 |
| eval_Vidtest1_TN2_s2026 | P0011 | 51.03 | 52.93 | 52.83 | 0.755 | báo nhầm |
| eval_Vidtest1_TN2_s2026 | bỏ sót | | | | | ổ gà #4 |
| eval_Vidtest1_TN4_1_s2026 | P0001 | 20.27 | 21.4 | 21.27 | 0.865 | đúng #2 |
| eval_Vidtest1_TN4_1_s2026 | P0003 | 49.6 | 50.13 | 49.83 | 0.866 | đúng #6 |
| eval_Vidtest1_TN4_1_s2026 | P0002 | 49.43 | 51.17 | 50.9 | 0.871 | trùng #6 |
| eval_Vidtest1_TN4_1_s2026 | bỏ sót | | | | | ổ gà #1, #4, #5 |
| eval_Vidtest2_TN2_s2026 | P0001 | 0.4 | 1.4 | 0.53 | 0.819 | báo nhầm |
| eval_Vidtest2_TN2_s2026 | P0002 | 2.37 | 2.8 | 2.47 | 0.709 | báo nhầm |
| eval_Vidtest2_TN2_s2026 | P0003 | 11.8 | 13.47 | 13.37 | 0.855 | đúng #1 |
| eval_Vidtest2_TN4_1_s2026 | P0001 | 11.9 | 13.47 | 12.33 | 0.832 | đúng #1 |
| eval_Vidtest3_TN2_s2026 | P0001 | 0.0 | 0.9 | 0.6 | 0.901 | bỏ qua (vùng không chắc #3) |
| eval_Vidtest3_TN2_s2026 | P0002 | 1.53 | 7.53 | 2.03 | 0.821 | báo nhầm |
| eval_Vidtest3_TN2_s2026 | P0003 | 6.77 | 7.53 | 7.3 | 0.727 | báo nhầm |
| eval_Vidtest3_TN2_s2026 | P0004 | 8.27 | 12.2 | 9.8 | 0.737 | báo nhầm |
| eval_Vidtest3_TN2_s2026 | P0005 | 16.0 | 17.3 | 17.07 | 0.881 | đúng #1 |
| eval_Vidtest3_TN2_s2026 | P0006 | 17.9 | 18.93 | 18.9 | 0.768 | báo nhầm |
| eval_Vidtest3_TN4_1_s2026 | P0001 | 0.0 | 0.73 | 0.4 | 0.865 | bỏ qua (vùng không chắc #3) |
| eval_Vidtest3_TN4_1_s2026 | P0002 | 5.43 | 6.17 | 5.8 | 0.659 | báo nhầm |
| eval_Vidtest3_TN4_1_s2026 | P0003 | 13.57 | 13.9 | 13.57 | 0.701 | báo nhầm |
| eval_Vidtest3_TN4_1_s2026 | P0004 | 15.97 | 17.13 | 17.0 | 0.775 | đúng #1 |
| eval_Vidtest4_TN2_s2026 | P0001 | 0.0 | 7.3 | 3.73 | 0.832 | báo nhầm |
| eval_Vidtest4_TN2_s2026 | bỏ sót | | | | | ổ gà #1 |
| eval_Vidtest4_TN4_1_s2026 | bỏ sót | | | | | ổ gà #1 |

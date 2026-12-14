# HƯỚNG DẪN GÁN NHÃN – TẬP KIỂM THỬ ĐƯỜNG ƯỚT

Tập này **chỉ dùng để đánh giá** các mô hình TN4-1 và TN5. Không bao giờ đưa vào huấn luyện.

Ảnh được giao ở trạng thái chưa có nhãn, và chưa chạy mô hình nào trên đó. Người gán nhãn phải tự vẽ toàn bộ khung.

## 1. Tạo project trên Roboflow

1. Vào **Create New Project** và chọn **Object Detection**. Đặt tên ví dụ `wet-test-hue`. Để chế độ riêng tư (Private) nếu tài khoản cho phép.
2. Khai báo đúng **hai lớp**, viết thường, không dấu:
   - `pothole`: ổ gà;
   - `khong_chac`: vùng không chắc là ổ gà. Khi chấm điểm, vùng này được bỏ qua.
3. **Upload** toàn bộ thư mục `images/` (hoặc tệp zip).
   - Khi Roboflow hỏi cách chia tập, chọn đưa **100% vào Test**.
   - **Không** bật Auto-Label, Label Assist hay "Smart Polygon". Mọi khung phải do người vẽ.

## 2. Quy tắc gán nhãn

Giống quy tắc ở Bảng 2.2 của khóa luận, bổ sung các trường hợp có nước.

| Trường hợp | Cách gán |
|---|---|
| Ổ gà khô, biên rõ | Khung `pothole` ôm sát miệng hố (chỗ lớp mặt bị bong) |
| **Ổ gà đọng nước** | Khung `pothole` bao cả phần nước bên trong hố |
| **Ổ gà nằm cạnh vũng nước** | Chỉ vẽ khung cho ổ gà. **Không** vẽ khung cho vũng nước |
| **Vũng nước trên mặt đường phẳng**, vệt bánh xe ướt, mặt đường bóng, phản chiếu trời/cây | **Không vẽ khung** |
| Không phân biệt được là ổ gà hay vũng nước | Vẽ khung `khong_chac` (không dùng `pothole`) |
| Nhiều ổ gà tách biệt | Mỗi ổ gà một khung |
| Ổ gà nối liền thành một vùng bong tróc liên tục | Một khung cho cả vùng |
| Ổ gà bị che hoặc ở mép ảnh | Vẽ phần nhìn thấy |
| Ổ gà nhỏ ở xa | Vẽ nếu chắc chắn. Không chắc thì dùng `khong_chac` |
| Nắp cống, vết nứt, miếng vá, vạch sơn | Không vẽ |
| **Ảnh không có ổ gà nào** (chỉ có vũng nước, đường ướt) | Bấm **Mark Null**. Đây là ảnh quan trọng nhất để đo báo nhầm |
| Ảnh hoàn toàn không đánh giá được (không thấy mặt đường, ngập kín) | Xóa ảnh khỏi project và ghi tên vào danh sách loại (mục 4) |

Ghi nhớ thêm:
- Mỗi ảnh phải **hoặc** có ít nhất một khung, **hoặc** được Mark Null. Không được để ảnh ở trạng thái "Unannotated".
- Không cần cố vẽ thật đẹp. Cần **nhất quán**: cùng một kiểu tình huống thì gán cùng một cách.

## 3. Kiểm tra chéo trước khi xuất

- Một người gán, một người khác xem lại toàn bộ.
- Chỗ hai người không thống nhất thì đổi sang `khong_chac`.
- Ghi lại tên người gán và người kiểm tra (để ghi vào khóa luận).

## 4. Xuất dữ liệu

1. Vào **Generate → New Version**.
   - **Preprocessing:** chỉ giữ **Auto-Orient**. Tắt Resize, hoặc chọn "Fit within 1280". Không chọn Stretch.
   - **Augmentation:** **không chọn gì**.
2. **Export** theo định dạng **YOLOv11**, chọn Download zip.
3. Gửi tệp zip đó cho người chạy đánh giá.
   - Giải nén vào `data/wet_test_export/`.
   - Kèm tệp `loai_bo.txt` liệt kê các ảnh đã xóa và lý do.

## 5. Quy tắc bắt buộc

- **Không sửa nhãn sau khi đã xem kết quả mô hình** trên tập này, kể cả khi thấy mô hình "đúng" ở chỗ chưa gán. Nếu buộc phải sửa vì lỗi rõ ràng (vẽ nhầm ảnh, lệch lớp), ghi lại thay đổi và lý do.
- `manifest.csv` cho biết nguồn từng ảnh:
  - ảnh từ video Cam_test/Cam_test1: hai video này đã được dùng để so sánh định tính TN4-1/TN5;
  - ảnh báo chí: có ghi bài báo nguồn.

  Kết quả sẽ được báo cáo **tách theo nguồn**.
- Ảnh báo chí chỉ dùng nội bộ cho nghiên cứu. **Không công khai lại** bộ ảnh hay project Roboflow này.

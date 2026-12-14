# Ứng dụng phát hiện ổ gà trên Windows

Chỉ **suy luận** trên CPU, không cần GPU NVIDIA. Nhận đầu vào từ ảnh, thư mục ảnh, video, webcam hoặc **camera điện thoại** (qua VDO.Ninja).

## Cài đặt (một lần)
```
cd <repo>
pip install -r requirements\windows.txt
```
Mô hình mặc định: `models\yolo11n_TN4_1_s2026.pt`. Đây là YOLO11n của **Thí nghiệm 4, cấu hình TN4-1** (dữ liệu Huế của TN2 + ảnh ổ gà thực địa mới, seed 2026), được chọn vì có mAP@50 cao nhất trên **tập kiểm định** Huế (cũ + mới); tập test không dùng để chọn. Trung bình 3 seed của TN4-1: test cũ 80 ảnh mAP@50 = 75,0%, Recall = 65,6%; test ảnh thực địa Recall = 35,6%, tức là **vẫn bỏ sót nhiều ổ gà** ở ngưỡng 0,5, nhất là trên ảnh thực địa. Mô hình cũ `yolo11n_XL_s42.pt` vẫn giữ trong `models\` để so sánh. **Chưa xử lý được vũng nước phản chiếu** (vẫn bị nhận nhầm là ổ gà). Hãy coi ứng dụng là công cụ hỗ trợ, không thay thế kiểm tra thực địa.

Muốn dùng mô hình khác: lấy `weights/best.pt` của run tương ứng trong `kaggle_outputs/nb02/results/runs/<run_id>/`, rồi chọn file đó trong giao diện hoặc truyền qua `--weights`.

## Cách 1: giao diện (dễ nhất)
Nháy đúp **`run_app.bat`**, chọn nguồn, chọn ngưỡng rồi bấm **Bắt đầu**.

## Cách 2: dòng lệnh
```
python -m app.main image  D:\anh\duong.jpg            (một ảnh)
python -m app.main image  D:\anh                      (cả thư mục; phím bất kỳ = ảnh sau, B = ảnh trước)
python -m app.main video  D:\video\duong.mp4 --save
python -m app.main webcam 0
python -m app.main phone  CAM_HUE_01 --password CHANGE_ME
python -m app.main image  D:\anh --no-show            (xử lý hàng loạt, chỉ lưu kết quả)
```
Phím tắt trong cửa sổ: **Q/ESC** thoát · **SPACE** tạm dừng · **S** chụp ảnh · **+ / -** đổi ngưỡng confidence.

`--save` lưu vào `outputs\<thời điểm>_<nguồn>\`: ảnh hoặc video đã vẽ khung (`annotated.mp4`) và `detections.csv` (thời điểm, khung hình, tọa độ, confidence).

## Camera điện thoại
1. Máy tính và điện thoại đều cần có Internet (không bắt buộc cùng mạng Wi-Fi).
2. Trên máy tính, chạy chế độ `phone` (hoặc chọn "Camera điện thoại" trong giao diện, bấm "Chép link cho điện thoại").
3. Trên điện thoại, mở link bằng Chrome hoặc Safari rồi cho phép dùng camera:
   `https://vdo.ninja/?push=CAM_HUE_01&password=CHANGE_ME&webcam&facing=rear&width=1280&height=720&fps=30`
4. Mật khẩu trong link phải giống mật khẩu trên máy tính. **Nên đổi mật khẩu riêng** vì server VDO.Ninja là server công cộng.

## ⭐ Cách khảo sát khuyên dùng khi chạy xe máy: quay trên iPhone, xử lý sau
Truyền trực tiếp qua 4G làm VDO.Ninja tự hạ chất lượng xuống khoảng 360p, nén mạnh và mất khung hình. Ổ gà khi đó chỉ còn vài chục pixel, nên đi xe 10–15 km/h gần như không bắt được. Quay thẳng trên iPhone sẽ giữ được hình 1080p đầy đủ, và máy tính xử lý **mọi khung hình** sau chuyến đi.

1. **Gắn iPhone lên giá chống rung ở tay lái** (không cầm tay). Hướng camera xuống mặt đường, nhìn khoảng 3–10 m phía trước.
2. **Cài đặt Camera của iPhone:** quay **1080p 60 fps** (Settings → Camera → Record Video). Nếu máy có thì bật **Action Mode** (iPhone 14 trở lên) để chống rung. 60 fps cho mỗi khung hình ít nhòe hơn 30 fps.
3. Bật app ghi GPS (GPX), rồi quay video bằng app Camera. Đi chậm 10–20 km/h, quay ban ngày.
4. Chép file `.MOV` và `.gpx` sang máy tính. Mở phần mềm, chọn **Video**, chọn file (giờ bắt đầu quay **tự điền** từ file iPhone), rồi bấm **Bắt đầu**. Xong thì sang mục **4. Tạo bản đồ**.
   Hoặc chạy bằng một lệnh: `python -m app.main video D:\IMG_0123.MOV --save --gpx D:\hanh_trinh.gpx --no-show`

**Chống báo nhầm khi rung** (mặc định đã bật, ô "Lọc khung nhòe/rung"):
- Bỏ qua khung hình **nhòe** (độ nét thấp hơn 35% mức thường gặp gần đó) và khung **rung mạnh** (camera dịch hơn 6% chiều rộng giữa hai khung). Dòng trạng thái hiện `[skip: blur]` hoặc `[skip: shake]`.
- Chỉ nhận ổ gà **dưới vạch vàng** (85% dưới của ảnh, tức vùng mặt đường); bỏ phần trời, xe phía xa và chữ trên ảnh. Chỉnh bằng `--roi-top`.
- Tracker **BoT-SORT có bù chuyển động camera** (`app/trackers/pothole_botsort.yaml`): ít đổi ID khi rung.
- Video/điện thoại theo dõi từ ngưỡng **0,3**. Một ổ gà chỉ được ghi khi xuất hiện ≥ 5 lần, kéo dài ≥ 0,3 giây và có độ tin cậy trung bình ≥ 0,4. Ổ gà ở xa thường chỉ đạt 0,3–0,45 nhưng được thấy liên tục nhiều khung, còn báo nhầm do rung chỉ lóe lên 1–2 khung. Chế độ ảnh vẫn dùng ngưỡng 0,5 như bài báo.
- Đã thử trên `CAM_CODE/Cam_test.mp4` (xe máy, đường ướt): ghi 5 ổ gà, cả 5 đều là ổ gà thật. Cấu hình cũ (ngưỡng 0,5, lọc mạnh) chỉ ghi được 3 ổ.
- Nếu vẫn báo nhầm nhiều: tăng `--min-mean-conf 0.5`, `--blur-ratio 0.55` và giảm `--max-shift 0.04`. Nếu bỏ sót nhiều: giảm `--min-hits 4`.
- **Chế độ nhạy** (ô trong giao diện, hoặc `--min-hits 3 --min-duration 0.1`): bắt thêm một ít ổ gà nhưng thêm báo nhầm. Trên 3 video thử: +1 ổ gà thật, +3 báo nhầm (rác, nắp cống ướt, vũng nước). Chỉ dùng khi có người xem lại ảnh từng ổ gà trên bản đồ. Không nên giảm xuống 2 lần: +1 ổ gà thật nhưng +6 báo nhầm.
- Không nên dùng `--imgsz 960`: khi thử, mô hình (huấn luyện ở 640) sinh ra khung sai rất lớn.

**Cải thiện tận gốc: huấn luyện lại mô hình.** Mô hình hiện tại chỉ học **ảnh tĩnh chụp lúc đi bộ**.
- Dùng `python -m tools.extract_frames video*.MOV --out data/moto_frames` để trích khung hình từ video đi xe.
- Gán nhãn trên Roboflow, gồm cả ảnh **không có ổ gà nhưng bị báo nhầm** (hard negative).
- Gộp vào tập train rồi huấn luyện lại trên Kaggle.

## Mỗi ổ gà một ID + bản đồ (iPhone, cách A: ghép GPS sau chuyến đi)
**Trước khi đi**
1. Máy tính: **Settings → Time & language → Date & time → Sync now**. Đồng hồ lệch 1 giây gây sai khoảng 8 m khi đi 30 km/h.
2. iPhone: cài app ghi hành trình **có xuất file GPX** (ví dụ *Open GPX Tracker*), cho ghi 1 giây một điểm nếu app hỗ trợ, rồi bấm **bắt đầu ghi**.
3. Mở phần mềm (`run_app.bat`), chọn **Camera điện thoại**, giữ tích **"Lưu kết quả + ghi từng ổ gà theo ID"**, rồi bấm **Bắt đầu**. Trên iPhone, mở link VDO.Ninja bằng **Safari**.

**Trong khi đi:** mỗi ổ gà được gán một ID (`ID 5 0.73` trên khung). Một ổ gà chỉ được ghi một lần, khi đã xuất hiện ít nhất 3 lần với độ tin cậy ≥ ngưỡng. Phần mềm lưu ảnh lúc thấy rõ nhất và thời điểm đó. Dòng trạng thái hiện `saved: N`, là số ổ gà đã ghi.

**Sau khi đi:** dừng ghi trên app GPS, xuất file `.gpx` rồi gửi sang máy tính. Trong phần mềm, ở mục **4. Tạo bản đồ**, chọn phiên (mặc định là phiên mới nhất) và file `.gpx`, rồi bấm **Tạo bản đồ**. Bản đồ mở ngay trong trình duyệt.

Kết quả nằm trong `outputs\<phiên>\`:
| File | Nội dung |
|---|---|
| `potholes_raw.csv`, `potholes/P0001.jpg…` | Mỗi ổ gà một dòng (ID, thời điểm, độ tin cậy) và ảnh, ghi trong lúc đi |
| `map/ban_do_o_ga.html` | Bản đồ: đường đi màu xanh, điểm ổ gà màu đỏ; bấm vào điểm để xem ảnh, thời gian, độ tin cậy, link Google Maps |
| `map/potholes.csv` | Mỗi **điểm** trên bản đồ (các ổ gà cách nhau dưới 8 m được gộp lại) |
| `map/potholes_all.csv` | Từng ổ gà kèm tọa độ (trước khi gộp) |
| `map/potholes.kml`, `.geojson` | Mở bằng Google My Maps hoặc Google Earth |

**Lưu ý về độ chính xác**
- Tọa độ là vị trí của điện thoại lúc thấy ổ gà rõ nhất. Sai số GPS khoảng 5–10 m, và ổ gà thường nằm phía trước vài mét.
- Hình từ điện thoại về máy tính trễ khoảng 0,3–1 giây. Có thể bù bằng ô **Lệch giờ** (ví dụ `-0.5`) hoặc tham số `--time-offset -0.5` khi chạy.
- Nếu thông báo "ổ gà nằm ngoài thời gian của file GPX": kiểm tra lại file GPX có đúng chuyến đi không, và đồng hồ máy tính có lệch không (chỉnh ô **Lệch giờ**).
- Với video quay sẵn: nhập **giờ bắt đầu quay** (theo giờ máy, ví dụ `2026-11-14 16:05:30`) để ghép được GPS.

Dòng lệnh tương đương:
```
python -m app.main phone CAM_HUE_01 --password <mật_khẩu> --save
python -m app.make_map outputs\<phiên> --gpx hanh_trinh.gpx --open
```

## Tốc độ (đo trên máy này: Intel CPU, 16 GB RAM)
- Ảnh / video: khoảng 100 ms mỗi khung hình, tức 10–12 khung hình/giây.
- Webcam / điện thoại: video vẫn hiển thị mượt; việc nhận diện chạy ở luồng riêng trên khung hình mới nhất. Dòng trạng thái có chỉ số `lag`, là số khung hình mà kết quả nhận diện đang chậm hơn hình hiển thị.
- Muốn nhanh hơn: `pip install openvino`, sau đó thêm `--openvino` (lần đầu chương trình sẽ tự chuyển đổi mô hình).

## Đã kiểm thử
- Chế độ ảnh và video chạy không mở cửa sổ (`--no-show`) trên ảnh test; số ổ gà phát hiện khớp với `tools/test_predictions.py`.
- Chế độ điện thoại thử bằng server tín hiệu cục bộ và bộ phát giả lập (`tools/fake_publisher.py` của dự án Cam): nhận được 696 khung hình 960×540, nhận diện khoảng 100 ms mỗi khung hình.
- **Chưa thử với điện thoại thật qua server VDO.Ninja công cộng**: cần anh/chị tự kiểm tra lần đầu.

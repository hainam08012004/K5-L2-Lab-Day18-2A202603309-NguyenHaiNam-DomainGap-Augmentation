# Báo cáo Day 18

Mã số: 2A202603309
Link fork GitHub: https://github.com/hainam08012004/K5-L2-Lab-Day18-2A202603309-NguyenHaiNam-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (local), CPU (Intel Core i7-6820HQ 2.70GHz, torch 2.14.1+cpu)

## 1. Dữ liệu và rà nhãn

Sau khi rà toàn bộ 24 ảnh `test_real` (`results/test_labels.xml`) và 30 ảnh `real_train` (`results/train_labels.xml`) rồi đối chiếu trên `results/test_labels.jpg` và `results/train_labels.jpg`, kết quả từ lệnh `python scripts/lab.py labels` như sau:

- Tập `test_real` (24 ảnh): `107 car, 26 person` — so với gán sẵn: `giữ nguyên 123, chỉnh 1, thêm 9, xóa 19`.
- Tập `real_train` (30 ảnh): `137 car, 13 person` — so với gán sẵn: `giữ nguyên 145, chỉnh 3, thêm 2, xóa 29`.

Các lỗi gán nhãn phổ biến của YOLO26x đã sửa gồm: (1) gán nhầm phần nắp capo xe gắn camera ở sát mép dưới ảnh thành `car` — xảy ra dày đặc trên 16 ảnh `real_train` như `r045.jpg`, `r047.jpg` (tới 2 box/ảnh ở `y=268..300`) và trên `r019.jpg`, `r030.jpg` của `test_real`; (2) gán nhầm người đang đi xe đạp thành `person` ở `r011.jpg` (2 người), `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`; (3) gán nhầm biển báo/bụi cây thành vật thể như biển xanh trong `r031.jpg`, cọc/biển trắng trong `r030.jpg` và bụi hoa trong `r014.jpg`; (4) gán trùng lặp nhiều box trên cùng một xe hoặc cắt vụn xe bị che (`r028.jpg`, `r032.jpg`, `r058.jpg`) và bỏ sót người đi bộ ở xa hoặc trong vùng tối như 2 người ở vỉa hè trái trong `r015.jpg`, 1 người trong bóng tối cạnh cột đèn ở `r021.jpg` và 2 người đi bộ bên phải trong `r058.jpg` (kèm chỉnh box bị cắt nửa người).

Một trường hợp khó quyết định là `r028.jpg` khi chiếc xe bán tải trắng ở tiền cảnh che một phần chiếc SUV đen đỗ ngay phía sau và một sedan phía trái bị hai người đi bộ chắn ngang làm model tách thành 2 box rời: tôi gộp hai mảnh sedan sau chân người đi bộ thành một box `car` sát phần nhìn thấy và giữ riêng box cho chiếc SUV đen phía sau vì phần nóc/cửa kính vẫn lộ rõ, đồng thời xóa box `4:C` chỉ rộng 7 px ở mép trái `r027.jpg` vì nhỏ hơn ngưỡng 12×12 px và lẫn vào chân biển báo.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 68.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.2 | 62.6 | 25.9 | 74.3 |
| synth_only | 31.0 | 46.6 | 15.4 | 99.8 |

Khi chỉ train bằng 448 ảnh CARLA (`synth_only`), model đạt 99.8 AP50 trên `test_synth` nhưng tụt xuống chỉ còn 31.0 AP50 trên `test_real`, tạo ra domain gap 68.8 điểm AP50 (recall trên ảnh thật chỉ đạt 27.8 dù precision đạt 92.5). Quan sát `results/synth_only_misses.jpg`, model bỏ sót hàng loạt xe đỗ san sát và xe tải hộp trong `r011.jpg` (bỏ sót xe tải Penske và các xe nhỏ phía sau), bỏ sót toàn bộ nhóm người đi bộ nhỏ ở vỉa hè trái và xe đỗ gần mép phải trong `r015.jpg`, cũng như các người đi bộ đứng trong vùng bóng râm đậm ở `r026.jpg` và xe đỗ ở bãi trong `r028.jpg`.

Sự khác biệt lớn giữa ảnh thật và ảnh mô phỏng thể hiện rõ qua `results/synth_only_batch.jpg`: ảnh CARLA có độ tương phản phẳng, nền đường trống trải chỉ có 1–2 vật thể tách biệt, nhiều cảnh đêm/mưa/sương mù và gần một nửa ảnh bị một chiếc xe buýt CARLA cỡ lớn chắn ngang giữa khung hình; trong khi ảnh thật đường phố Mỹ có mật độ xe đỗ dày, ánh nắng gắt tạo bóng đổ đậm, nhiều xe cỡ nhỏ ở xa và các phương tiện/cảnh quan đa dạng hơn nhiều.

## 3. Quá trình thử nghiệm

Trước khi lọc dữ liệu, tôi kiểm tra 448 ảnh trong `data/images/synth/` và `data/synth.csv`, phát hiện 217 ảnh `n_car=0` (toàn bộ có xe buýt CARLA chắn ngang hoặc kẹt tường), 24 ảnh có box `car` chỉ là khe bánh xe 4–7 px dưới gầm xe buýt (như `train-s-03-0009`), 5 ảnh gắn nhãn `car` cho chính nắp capo xe mô phỏng và 16 ảnh `n_car>0` vẫn bị xe buýt che phần lớn khung hình; tổng cộng 260 ảnh được đưa vào `experiments/synth_exclude.txt` để giữ lại 188 ảnh đường phố sạch (trong đó có 92 ảnh ban ngày `night=0`).

1. **thu1 (`real=1, synth=200`, không aug, `imgsz=480`)**: Giả thuyết rằng thêm 200 ảnh mô phỏng sẽ bổ sung mẫu `person` và `car` cho `real_only`. Kết quả AP50 thật tăng nhẹ từ 44.2 lên 45.5 (`car` 68.2, `person` 22.8). Quan sát `results/thu1_batch.jpg` cho thấy ảnh thật chỉ chiếm 13% (30/230) và nhiều ảnh synth là xe buýt chắn ngang nên `person` bị kéo tụt bởi domain gap. Quyết định: giảm `synth.count` xuống 100 ở lượt sau.
2. **thu2 (`real=1, synth=100`, không aug, `imgsz=480`)**: Giả thuyết rằng giảm synth xuống 100 tăng tỉ lệ ảnh thật lên 23% (30/130) và tăng lên 24 epoch để giữ đặc trưng ảnh thật. AP50 thật tăng lên 48.8 (`car` 64.4, `person` 33.1, recall 56.4). Xem `results/thu2_batch.jpg` vẫn thấy nhiều ảnh xe buýt chắn và box khe bánh xe (`train-s-03-0009`, `train-s-04-0029`). Quyết định: giữ `100` ảnh synth nhưng thử lọc bằng `synth_exclude.txt`.
3. **thu3 (`real=1, synth=100` có `exclude`, không aug, `imgsz=480`)**: Giả thuyết loại bỏ 260 ảnh xe buýt/lỗi sẽ giúp ảnh đầu vào sạch hơn. Kết quả AP50 thật đạt 46.4 (`car` 61.1, `person` 31.7), thấp hơn `thu2` 2.4 điểm. Kiểm tra `results/thu3_batch.jpg` và `results/thu3_misses.jpg` cho thấy dù không còn xe buýt, nhóm 100 ảnh sạch lại có tỉ lệ ảnh đêm/sương mù cao (4/6 ảnh synth trong batch đầu là ảnh đêm/sương như `train-s-01-0075`, `val-s-02-0002`), khiến model dự đoán nhầm các cột tối thành `person` ở `r011.jpg` và `r032.jpg` (precision giảm từ 74.3 xuống 70.0). Quyết định: tạm giữ tập nền `thu2` để đo tác động riêng của augmentation đơn giản.
4. **thu4 (`thu2` + augmentation đơn giản `fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, translate=0.1, scale=0.4`)**: Giả thuyết biến đổi màu sắc, lật và thu phóng sẽ bù đắp số lượng ảnh thật ít và giúp nhận diện xe/người ở nhiều kích thước/ánh sáng. Kết quả AP50 thật tăng vọt lên **57.1** (`car` 71.9, `person` 42.2, recall 60.2, precision 79.2). Quan sát `results/thu4_batch.jpg` thấy các khung hình thu nhỏ vẫn giữ box khớp chặt vật thể, và trong `results/thu4_misses.jpg` model đã phát hiện được người đi bộ lớn ở `r024.jpg` và `r026.jpg`. Quyết định: lấy `thu4` làm nền, thử thêm augmentation nâng cao online.
5. **thu5 (`thu4` + `mosaic=1.0, mixup=0.15`)**: Giả thuyết ghép 4 ảnh và trộn ảnh sẽ tăng mật độ vật thể nhỏ và làm mờ ranh giới hai miền. Kết quả AP50 thật tụt xuống 49.3 (`car` 68.8, `person` 29.8). Soi `results/thu5_batch.jpg` thấy kết hợp `mosaic=1.0` với `scale=0.4` cắt vụn xe ở mép ghép (`train-s-03-0009`, `r046.jpg`), thu nhỏ các dãy xe ở `r059.jpg` thành vệt quá bé và tạo các đường nối giả giữa ảnh buýt CARLA với ảnh thật, làm `thu5_misses.jpg` bị dự đoán nhầm vào nắp capo ở `r011.jpg`. Quyết định: bỏ `mosaic`/`mixup`, quay lại nền `thu4` để thử augmentation nâng cao offline.
6. **thu6 (`thu4` + `offline`: `copies=1, apply_to="synth", style="fda", paste_car=4, paste_person=3`)**: Giả thuyết đổi phổ màu theo `real_train` và dán thêm người/xe cắt sẵn sẽ kéo ảnh synth về gần miền thật. Kết quả đạt 52.1 AP50 (`car` 69.0, `person` 35.3), vẫn thấp hơn `thu4`. Kiểm tra `results/thu6_augmented.jpg` thấy `fda` hoạt động ổn trên ảnh ngày nhưng tạo quầng sáng cầu vồng giả rất gắt trên nền nhựa tối của ảnh CARLA ban đêm, đồng thời thêm 100 bản sao synth làm tỉ lệ ảnh thật giảm còn 13% (14 epoch). Quyết định: không dùng `fda` trên ảnh đêm; thử cân bằng 50–50 ảnh thật và ảnh synth ban ngày đã lọc.
7. **thu7 (`real=3` + 90 ảnh synth `night=0` lọc qua `synth_exclude.txt` + aug của `thu4`)**: Giả thuyết cân bằng 90 ảnh thật và 90 ảnh mô phỏng ban ngày sạch sẽ loại nhiễu đêm/xe buýt. Kết quả đạt 52.1 AP50 (`car` 71.4, `person` 32.7). Soi `results/thu7_batch.jpg` thấy batch rất sạch, nhưng lặp 30 ảnh thật 3 lần khiến model overfit nhẹ vào bối cảnh `real_train` (precision giảm từ 79.2 xuống 73.5) và ít đa dạng mẫu `person` hơn `thu4`. Quyết định: giữ lại tỉ lệ `real=1, synth=100` của `thu4` nhưng tăng độ phân giải `imgsz` lên 640 để khắc phục lỗi bỏ sót vật thể nhỏ.
8. **thu8 (`thu4` với `imgsz=640`)**: Giả thuyết tăng `imgsz` từ 480 lên 640 giúp các xe/người ở xa (thường rộng 12–24 px, bị thu nhỏ thêm bởi `scale=0.4`) giữ đủ chi tiết trên feature map stride 8. Kết quả đạt **67.5 AP50 thật** (`car` 80.0, `person` 55.1, recall 65.4, precision 78.4). Kiểm tra `results/thu8_misses.jpg` thấy model bắt được hầu hết người đi bộ và xe nhỏ ở `r032.jpg` và `r011.jpg`, các lỗi sót còn lại chủ yếu là xe khuất sâu trong bãi đỗ tối ở `r028.jpg`. Quyết định: thử thêm dán vật thể offline trực tiếp lên ảnh thật (không dùng `fda`) ở độ phân giải 640 để xem có tăng thêm không.
9. **thu9 (`thu8` + `offline`: `copies=1, apply_to="real", paste_car=3, paste_person=3`)**: Giả thuyết dán người và xe cỡ nhỏ lên nền ảnh thật (không đổi style) giúp tăng mẫu `person` và xe nhỏ mà không bị quầng `fda`. Quan sát `results/thu9_augmented.jpg` và `results/thu9_batch.jpg` thấy vật thể dán (`r045_c1.jpg`, `r055_c1.jpg`, `r065_c1.jpg`) nằm đúng phối cảnh đường và giữ box chính xác. Kết quả đạt recall 69.9 và precision 81.6 cao nhất ở ngưỡng 0.25, nhưng AP50 tổng đạt 63.5 (`car` 78.8, `person` 48.2), thấp hơn `thu8` 4.0 điểm do biên cắt ghép của cutout CARLA làm xếp hạng độ tự tin ở ngưỡng thấp kém mượt hơn trên người thật.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.2 | 62.6 | 25.9 | 51.1 | 70.8 | 74.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.0 | 46.6 | 15.4 | 27.8 | 92.5 | 99.8 |
| thu8 | 30+100+0 | 400 | 640 | 10 | 67.5 | 80.0 | 55.1 | 65.4 | 78.4 | 100.0 |
| thu9 | 30+100+30 | 400 | 640 | 10 | 63.5 | 78.8 | 48.2 | 69.9 | 81.6 | 99.9 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 57.1 | 71.9 | 42.2 | 60.2 | 79.2 | 100.0 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 52.1 | 69.0 | 35.3 | 57.9 | 76.2 | 100.0 |
| thu7 | 90+90+0 | 400 | 480 | 10 | 52.1 | 71.4 | 32.7 | 56.4 | 73.5 | 98.5 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 49.3 | 68.8 | 29.8 | 55.6 | 74.7 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.8 | 64.4 | 33.1 | 56.4 | 74.3 | 98.1 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 46.4 | 61.1 | 31.7 | 52.6 | 70.0 | 97.4 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 45.5 | 68.2 | 22.8 | 54.1 | 73.5 | 99.8 |

Cấu hình đã chọn là **thu8** (`real=1`, `synth.count=100`, augmentation đơn giản `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.4`, `iterations=400`, `imgsz=640`, `freeze=10`). So với `real_only` (44.2 AP50), `thu8` đạt **67.5 AP50**, cải thiện **+23.3 điểm AP50** (trong đó `car` tăng +17.4 lên 80.0 và `person` tăng +29.2 lên 55.1, recall tăng từ 51.1 lên 65.4, precision tăng từ 70.8 lên 78.4). Kết hợp ảnh mô phỏng ở tỉ lệ vừa phải (100 ảnh thay vì 200), augmentation màu sắc và tỉ lệ, cùng kích thước suy luận/huấn luyện `imgsz=640` đem lại hiệu quả vượt trội so với việc ghép mosaic/mixup hay chuyển phổ màu `fda` lên ảnh đêm.

Giới hạn của bằng chứng là toàn bộ 9 lượt thử đều so sánh và chọn cấu hình trên cùng một tập 24 ảnh `test_real` (chỉ có 26 nhãn `person` và 107 nhãn `car`) và chạy với một `seed=0` duy nhất. Việc tinh chỉnh nhiều vòng dựa trên một tập nhỏ dễ dẫn đến sai lệch chọn lọc (selection bias), khiến mức tăng +23.3 điểm trên `test_real` có thể cao hơn mức cải thiện thực tế trên tập ảnh chấm riêng có phân bố ánh sáng hoặc góc đường khác biệt.

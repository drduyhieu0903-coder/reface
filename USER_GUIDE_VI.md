# Hướng dẫn workbench React

Ứng dụng chính là React, không dùng các tab Streamlit cũ. Xem README để cài đặt và deployment-docker.md để chạy Docker.

## Kết nối

Mở http://localhost:3000 khi chạy Docker, hoặc URL Vite được in trong Terminal khi phát triển. Đăng nhập bằng email/password; không dùng static API key nữa. Tài khoản đầu tiên là admin được bootstrap khi cài đặt; các tài khoản tiếp theo chỉ do admin tạo trong **Quản lý người dùng**, với role admin/doctor/patient.

Phiên giữ bằng cookie HttpOnly, tải lại trang sẽ khôi phục qua `/api/auth/me`. Đăng xuất thu hồi phiên; đổi role thu hồi phiên của tài khoản được đổi. Không cho hạ quyền admin cuối cùng. Doctor/patient chỉ thấy job của mình, không tự thấy hồ sơ của người khác; chưa có phân công bác sĩ–bệnh nhân. Khi đổi origin máy chủ trong cài đặt, app xóa cache và trạng thái dữ liệu cũ rồi kiểm tra phiên trên máy chủ mới. Xem docs_and_research/AUTH_DATABASE.md để cài đặt database/tài khoản.

## Marker và video

- Tải PDF hoặc tạo PNG với dictionary, ID, kích thước cạnh và DPI cụ thể.
- In 100%, không fit-to-page. Đo cạnh thực tế; không đoán kích thước chỉ từ vị trí dán.
- Khai đúng dictionary/ID/kích thước cho từng marker trong job. Không khai marker 15 mm thành 30 mm.
- Quay nhiều góc, ánh sáng đều, tránh rung và phản quang, biểu cảm trung tính, marker rõ.
- Kiểm tra marker có thể chú thích ảnh trước khi dựng. Kích thước nhập tại công cụ kiểm tra áp dụng cho tất cả marker trong ảnh; chỉ dùng bộ đồng kích thước để diễn giải pose.

## Hiệu chuẩn camera

Dùng cùng camera/lens/độ phân giải như scan. Tải target ChArUco và in đúng kích thước. ChArUco cần ít nhất 8 góc hợp lệ, ArUco ít nhất 3; upload tối đa 16 ảnh cùng độ phân giải. Có thể nhập JSON ma trận K/distortion đã có. Mỗi tài khoản giữ profile riêng trong PostgreSQL. Profile được snapshot khi gửi job; sửa/reset sau đó không thay đổi job đã gửi.

Reprojection thấp không chứng minh sai số bề mặt mô mềm. Target không được co giãn để vừa giấy vì sẽ thay đổi kích thước vật lý.

## Tạo và theo dõi job

Chọn video, engine và preset. Bắt đầu CPU/fast. GPU chỉ dùng khi capabilities báo khả dụng; GPU Apple không phải NVIDIA CUDA. Job GPU không được coi CPU fallback là thành công.

Trạng thái: queued → running → succeeded / failed / cancelled. Mỗi job chạy trong process con riêng. Đọc mã lỗi/giai đoạn nếu thất bại. Thao tác hủy và xóa xóa job và tệp liên quan, không chỉ tạm dừng.

## Mô hình và báo cáo

Job thành công có viewer OBJ/STL/PLY và file kết quả thật. Phép đo chỉ có đơn vị mm nếu mesh đã chuẩn hóa mm. Tải ZIP để giữ OBJ/MTL/texture và báo cáo. Phân tích bất đối xứng dùng job hoặc mesh upload (đơn vị mm). So sánh hai job hoàn tất trong workspace để đánh giá độ lặp lại và tải heatmap; hai scan giống nhau không tự chứng minh chính xác giải phẫu.

## Studio và phép đo thủ công

Trong **Studio mô hình 3D**, chọn một job thành công hoặc upload OBJ/STL/PLY riêng. Cắt theo giới hạn tọa độ, bóc viền, chia lưới/làm mịn hoặc đóng khối để xuất file dẫn xuất. Có thể xem bản gốc, bản dẫn xuất và tải file riêng; không ghi đè job, mốc đo hoặc báo cáo gốc. Kết quả xử lý geometry không kèm texture/MTL; đóng khối chỉ thành công nếu mesh thực sự kín.

Công cụ texture nhận ảnh gốc và mask cùng kích thước; vùng trắng là vùng sửa. Chọn inpaint, làm mềm hoặc hòa màu, rồi tải PNG dẫn xuất. Đây là sửa hình thức texture, không phải bổ sung dữ liệu giải phẫu đo được.

Trong viewer, chọn hai điểm để đo đường thẳng, nhiều điểm để đo đường gấp khúc, hoặc chọn đa giác có thứ tự để ước lượng diện tích chiếu. Có thể xuất điểm và số đo JSON. Đường gấp khúc nối các đoạn thẳng được chọn, **không phải đường trắc địa tự động trên da**; diện tích chiếu **không phải diện tích bề mặt vạt da**. Mesh phải có đơn vị mm để diễn giải mm/mm².

## Chia sẻ canvas

- Trong một dự án 3D Studio, chủ sở hữu mở **Chia sẻ**, nhập email và cấp quyền **Chỉ xem** hoặc **Có thể sửa**. Người nhận đăng nhập bằng email đó để mở dự án từ liên kết hoặc từ mục **Được chia sẻ với tôi**.
- Nét vẽ, số đo và ghi chú đồng bộ theo từng thao tác. Khi một người làm mịn, cắt, hàn lưới hoặc vá texture, Studio hiển thị tên người giữ khóa. Kết quả tự lưu vào lịch sử và các trình duyệt đang mở tải bản mới, giữ góc nhìn hiện tại.
- **Lịch sử phiên bản** cho phép xem lại mô hình và ghi chú tại từng thời điểm. Bản tái tạo gốc là **v0**. Chủ sở hữu và người có quyền sửa có thể khôi phục một bản, tạo thêm phiên bản trong lịch sử.
- **Hoàn tác chỉnh lưới** giữ các đánh dấu hiện tại và quay lưới hoặc texture về trước lần chỉnh gần nhất của bạn. Nút khả dụng khi bạn là người chỉnh bộ tệp hiện tại và bản trước thao tác đó còn trong lịch sử.

## Dữ liệu và giới hạn

Video kiểm tra khung hình được xóa sau thao tác. Video/frame trung gian của job được xóa khi job kết thúc; các tệp kết quả ngoài canvas mặc định hết hạn sau 7 ngày. Canvas và lịch sử được giữ đến khi xóa dự án. Lưu dữ liệu theo chính sách được phê duyệt.

Consultation AI yêu cầu đồng ý rõ ràng và chỉ gửi số liệu được cho phép, không gửi ảnh/video/định danh. Nội dung AI có thể sai; không phải chẩn đoán hay chỉ định phẫu thuật.

Sổ tay cũ ở docs_and_research/legacy_guides chỉ để tham khảo. Xem docs_and_research/MIGRATION.md về tiến độ chuyển các công cụ VSP chuyên sâu; không giả định mọi công cụ điêu khắc cũ đã có trong React.

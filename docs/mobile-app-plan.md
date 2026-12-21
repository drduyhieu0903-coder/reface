# Kế hoạch responsive mobile — các trang còn lại

Tiếp theo [mobile-studio-plan.md](mobile-studio-plan.md) (trang chỉnh sửa dự án). Người dùng chính
trên điện thoại: bác sĩ xem lại và chú thích ca bệnh, quay video bệnh nhân rồi tải lên ngay.

- Điện thoại: rộng ≤ 540px (dọc). Desktop giữ nguyên.
- Không viết test mới; chỉ sửa test có sẵn khi thay đổi làm chúng hỏng.
- Ngoài phạm vi: xóa `MeshViewer` và CSS `.viewer-panel` (code chết) — việc riêng.

Mỗi giai đoạn một commit.

## A — Nền chung

- [x] Nút, input, select cao tối thiểu 44px trên điện thoại (toàn app, qua CSS).
- [x] `DialogContent` và `AlertDialogContent` mặc định thành sheet trượt từ dưới lên trên điện thoại;
      bỏ class `dialog-sheet` gắn tay. Nút đóng dialog 44px.

## B — Sidebar

- [x] Giữ sidebar trượt từ trái (không thêm vuốt từ mép: đụng cử chỉ "quay lại" của iPhone).
- [x] Nút mở sidebar và link menu 44px; nút dời sát góc 4px để các khoảng căn theo nó giữ nguyên.

## C — Thư viện `/studio`

- [x] Dạng danh sách là mặc định trên điện thoại (lựa chọn vẫn nhớ trong tab như hiện tại).
- [x] Khung phiên đang tái tạo: 3 phiên mới nhất, không cuộn riêng, link "Xem tất cả" sang Lịch sử.
- [x] Nút chuyển dạng xem, xóa tìm kiếm, đóng dòng phiên đạt 44px.

## D — Tạo phiên tái tạo

- [x] Form một cột trên điện thoại.
- [x] Hai nút trên máy cảm ứng (theo kiểu con trỏ, nên có cả tablet): "Quay video" (camera sau) và "Chọn video có sẵn". Định dạng giữ
      mp4 / mov / avi (server chỉ nhận ba loại này).
- [x] Khi tải: phần trăm đã tải, nút "Hủy tải", nhắc giữ trang mở; giữ màn hình sáng khi trình
      duyệt hỗ trợ (Wake Lock); cảnh báo khi rời trang. Áp dụng mọi kích thước màn hình
      (tải lên qua XHR để có tiến độ, giữ CSRF và cách báo lỗi của `request`).

## E — Chi tiết phiên `/reconstructions/$jobId`

- [x] Tiến trình gọn trên điện thoại: "Bước 4/7: …" + thanh tiến độ; chạm để mở danh sách 7 bước dọc.
- [x] Giảm lề; mã job dài tự xuống dòng; nút tải ZIP và xóa dễ chạm.
- [x] Link "Lịch sử thao tác" cùng hàng nút sidebar (như trang chỉnh sửa dự án).

## F — Lịch sử `/history`

- [x] Mỗi phiên một thẻ: tên + trạng thái; thanh tiến độ khi đang chạy; ngày + engine (chữ nhỏ).
      Cả thẻ là link mở phiên.
- [x] Bộ lọc và tìm kiếm xếp gọn.
- [x] Trang mở đầu bằng tiêu đề (Lịch sử, Marker, Quản trị): tiêu đề cùng hàng nút sidebar.

## G — Marker và Đăng nhập

- [x] Marker: các ô nhập số một cột trên điện thoại.
- [x] Đăng nhập: phần A đã đủ (ô 44px, chữ 16px); không cần sửa thêm.

## H — Quản trị người dùng

- [x] Chỉ cần dùng được: bảng cuộn ngang trong khung, ô chọn quyền gọn hơn; dialog tạo tài khoản
      dùng sheet của phần A. Ô chọn quyền tối thiểu 200px (từ 260px), ô bảng và lề khung gọn hơn.

G và H chung một commit (cùng một khối CSS).

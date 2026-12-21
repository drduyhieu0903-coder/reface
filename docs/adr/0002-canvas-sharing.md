# Chia sẻ canvas Studio theo email, cộng tác real-time

Trạng thái đã chốt ngày 2026-11-19. Cả ba giai đoạn đã triển khai.

Owner chia sẻ **canvas Studio** của một dự án cho người khác theo email, với quyền **Xem** hoặc **Sửa**, và nhiều người cùng chỉnh trên canvas theo thời gian thực (kiểu Google Docs). Trước đây mỗi dự án chỉ owner và admin thấy (`JobStore.scoped`), Studio lưu bằng một `PUT /studio/project` ghi đè toàn bộ, không phát hiện xung đột.

## Quyền truy cập

- Quyền lưu theo email đã chuẩn hóa (`canvas_shares`: job, email, quyền), không theo user id. Email chưa có tài khoản vẫn share được; quyền có hiệu lực khi admin tạo tài khoản đúng email đó. Email tài khoản không sửa được sau khi tạo, nên khóa theo email là an toàn. Owner không dò được email nào đã có tài khoản.
- Không mời qua email, không gửi thông báo. Owner bấm "Sao chép liên kết" (`/studio/{jobId}`) và tự gửi. Người mở phải đăng nhập (app đã quay lại đúng dự án sau login) và email phải nằm trong danh sách share.
- Đăng nhập sai email: API trả 404 như dự án không tồn tại. UI hiện "Không tìm thấy dự án hoặc bạn không có quyền", email đang đăng nhập và nút "Đổi tài khoản". Không có "Yêu cầu quyền".
- Hai quyền: Xem, Sửa. Owner cố định, không chuyển quyền sở hữu. Chỉ owner và admin được share, đổi quyền, thu hồi.
- Role `patient` luôn chỉ được Xem, kiểm tra lúc mở canvas (lúc share có thể chưa biết role).
- Chỉ chia sẻ canvas: người nhận thấy thêm ảnh `preview_frontal.png` trên thẻ, không có trang chi tiết job, file kết quả, ZIP hay video. Đổi tên, xóa dự án chỉ owner.
- `/studio` có mục "Được chia sẻ với tôi" (thẻ: preview, tên dự án, tên owner, quyền của mình).
- Thu hồi quyền ngắt WebSocket của người đó ngay. Owner xóa dự án thì mọi quyền share mất theo. Owner bị vô hiệu hóa thì canvas vẫn còn với người được share; admin xử lý.
- Tối đa 50 email được share, 10 người mở cùng lúc ("Canvas đang đầy" cho người thứ 11).
- Người được share thấy mọi marks, kể cả ghi chú lâm sàng chưa hoàn chỉnh. Hộp thoại share cảnh báo điều này. Chú thích riêng tư để sau.

## Cộng tác real-time

- Giữ nguyên `api/services/studio_viewer/studio.html` (khớp Studio gốc), thêm lớp cầu nối: thao tác trong iframe gửi `postMessage` ra React, React giữ WebSocket (có cookie phiên) tới FastAPI; thao tác của người khác đi ngược lại. Không viết lại Studio bằng React.
- Đồng bộ bằng **log thao tác do server đánh số thứ tự**, không dùng CRDT/Yjs: chỉ một instance API (`compose.yml`), các mark là object độc lập, công cụ tẩy xóa nguyên object. Hai người sửa cùng một mark thì thao tác đến server sau thắng. Log thao tác dùng luôn cho audit.
- Mark (nét vẽ, phép đo, chú thích) đổi sang UUID. Hiện nét vẽ và phép đo không có id, chú thích dùng số đếm cục bộ nên sẽ trùng khi hai người tạo cùng lúc. Project cũ được gán id khi nạp.
- Marks đồng bộ từng thao tác. Làm mịn, cắt, hàn lưới và vá texture cần khóa độc quyền trong 120 giây. Studio gia hạn khóa khi còn thao tác. Khi hoàn thành, server lưu kết quả và báo cho các trình duyệt tải cùng một snapshot.
- Camera, chế độ hiển thị và ánh sáng là riêng từng người, không thuộc tài liệu chung.
- Presence: avatar người đang mở và con trỏ 3D có màu riêng trên mesh.
- Undo: mỗi người chỉ undo thao tác của mình. Refine/heal chỉ undo được khi chưa ai refine/heal tiếp; nếu đã có thì dùng lịch sử phiên bản.
- Mất kết nối: thao tác marks xếp hàng tối đa khoảng 1 phút rồi gửi lại; refine/heal bị tắt; có banner.

## Lưu và phiên bản

- Marks ghi ngay vào PostgreSQL. Studio cập nhật marks trong `studio_project.json` sau 30 giây không thao tác hoặc khi người cuối rời phòng. Lưới và texture tự lưu khi hoàn tất thao tác nặng.
- Mỗi thao tác nặng và mỗi 10 phút có marks mới tạo một phiên bản trong `canvas_versions`. Hệ thống giữ bản gốc v0, 50 phiên bản mới nhất và các phiên bản còn được tham chiếu tệp. Khôi phục tạo phiên bản mới. Owner và người có quyền Sửa được khôi phục.
- Tệp lịch sử nằm trong `versions/NNNN/` của dự án. Bản chỉ thay đổi marks tham chiếu bộ tệp hiện có. Bản Studio đã lưu trước khi bật lịch sử được giữ lại thành một phiên bản tự động.

## Thời hạn lưu

`API_RETENTION_DAYS` (mặc định 7) hiện xóa toàn bộ job, gồm cả canvas. Đổi thành: canvas (mesh gốc, texture, project Studio, phiên bản) không tự xóa, chỉ owner xóa; thời hạn 7 ngày chỉ áp cho file kết quả còn lại.

**Còn mở:** thời hạn lưu dữ liệu bệnh nhân là quyết định pháp lý của phòng khám; `deployment-docker.md` ghi hệ thống này không phải hệ thống lưu trữ hồ sơ y tế.

## Audit

Bảng `share_audit` ghi việc mở canvas, chia sẻ, đổi quyền, thu hồi, lưu snapshot và khôi phục phiên bản. Owner và admin xem được.

## Giai đoạn

1. Bảng share theo email, kiểm tra quyền ở mọi endpoint canvas, mục "Được chia sẻ với tôi", chặn mọi thứ ngoài canvas cho người được share, thu hồi, audit, sửa retention. Tạm giữ nút "Lưu", trả 409 nếu người khác đã lưu sau `saved_at` của bản đang mở.
2. Marks real-time qua WebSocket, presence và con trỏ 3D, tự lưu, undo theo người, xử lý mất kết nối, bỏ nút "Lưu".
3. Khóa lưới và texture, tự lưu snapshot, giữ camera khi nhận phiên bản mới và khôi phục từ lịch sử.

## Phương án đã bỏ

- Link công khai "ai có link đều xem": dữ liệu là ảnh mặt và mesh bệnh nhân.
- Người có quyền Sửa được share tiếp: owner phải kiểm soát ai thấy dữ liệu bệnh nhân.
- Chỉ phát hiện xung đột khi lưu, không real-time: người dùng muốn cộng tác kiểu Google Docs; chỉ dùng tạm ở giai đoạn 1.
- Yjs/CRDT: thêm dependency Python (`pycrdt`) mà không cần gộp văn bản đồng thời.
- Viết lại Studio bằng React: mất khớp với Studio gốc, phải làm lại heal, refine, đo, xuất PDF.

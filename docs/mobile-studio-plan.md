# Kế hoạch responsive mobile — trang chỉnh sửa dự án

Trang `/studio/$jobId` gồm hai phần: trang React bao ngoài (`apps/src/pages/studio-home.tsx`,
`apps/src/components/studio-viewer.tsx`, `apps/src/styles.css`) và Studio 3D trong iframe
(`api/services/studio_viewer/studio.html`). Studio **không sửa tay**: mọi thay đổi đi qua
`api/services/studio_viewer/build_template.py` rồi chạy lại

```powershell
$env:PYTHONUTF8 = 1; .venv\Scripts\python.exe -m api.services.studio_viewer.build_template
```

## Phạm vi

- Trang chỉnh sửa dự án (trang ngoài + Studio) và hai dialog mở từ đó: Chia sẻ, Lịch sử phiên bản.
- Điện thoại từ 360px, cả dọc lẫn ngang. Tablet (768–1024px) giữ bố cục desktop.
- Ngoài phạm vi: thư viện dự án, chi tiết phiên tái tạo, marker, lịch sử, đăng nhập, quản trị người dùng.

Studio coi là "điện thoại" khi khung rộng ≤ 560px.

## Giai đoạn

Mỗi giai đoạn một commit.

### GĐ0 — Phần đã làm (chưa commit)

- [x] Trang ngoài: nút quay lại cùng hàng nút mở sidebar, tiêu đề ≤ 2 dòng, nút "Chia sẻ" gọn,
      canvas tràn viền cao `100svh − 72px` (biến `--studio-height`).
- [x] Canvas Studio theo chiều cao thật của iframe; camera canh khung theo cả góc nhìn ngang.
- [x] Dock công cụ ở đáy, 3 nhóm (Mô hình / Vẽ / Đo) với nút chuyển nhóm ở cuối.
- [x] Bảng công cụ mở từ dưới lên, cao tối đa 52%.
- [x] Bảng Điều hướng thu gọn sẵn; Chụp ảnh / PDF / Lưu thành cột icon.
- [x] Bảng cài đặt của công cụ Vẽ/Đo mở ở dạng dải tiêu đề thu gọn.

### GĐ1 — Hành vi bảng và nút

Lỗi đang gặp: nhiều nút cùng sáng (Ánh sáng, Cắt gọt, Làm mịn) vì các bảng mở chồng lên nhau.

- [x] Mỗi lúc chỉ một bảng mở: mở bảng mới thì đóng bảng cũ. Áp dụng **cả mobile và desktop**.
- [x] Phân biệt hai loại nút:
  - Nút chế độ (Góc nhìn, Cọ vẽ, Tẩy xóa, Vẽ đường, Ghi chú, Đo thẳng, Theo da, Đo góc;
    Cắt gọt và Vá da khi đang chiếm chế độ chạm): chỉ nút chế độ hiện tại được tô nền xanh.
  - Nút bảng (Ánh sáng, Làm mịn): khi bảng đang mở chỉ có dấu nhỏ (viền hoặc chấm), không tô nền.
- [x] Đóng bảng Ánh sáng / Làm mịn thì chế độ trước đó vẫn giữ (đang vẽ thì vẽ tiếp).
- [x] Chạm vào mô hình chỉ thu bảng khi thao tác đó thay đổi mô hình (vẽ, tẩy, đo, ghi chú, vá,
      kéo tay cắt). Xoay mô hình ở chế độ Góc nhìn thì bảng vẫn mở. Thay cho quy tắc hiện tại
      (mọi lần chạm đều thu mọi bảng).

### GĐ2 — Phần đầu trang và dialog (trang ngoài)

- [x] "Hoàn tác chỉnh lưới" và "Lịch sử phiên bản" vào nút "⋯" (≤ 540px), mở một action sheet.
      Nút nằm cuối hàng trạng thái, thẳng dưới "Chia sẻ" (hai thao tác này là trạng thái của
      Studio). Người xem chỉ thấy "Lịch sử phiên bản".
- [x] Avatar người đang mở và trạng thái ("Bản đã lưu…", "Đang lưu…", lỗi) gộp một dòng.
- [x] Dialog Chia sẻ và Lịch sử phiên bản mở dạng sheet trượt từ dưới lên, rộng toàn màn hình.
- [x] Xem trước một phiên bản mở thành màn hình riêng toàn màn hình, chỉ để xem, không có dock
      công cụ; nút quay lại danh sách phiên bản.

### GĐ3 — Chế độ tập trung

iPhone Safari không cho một phần tử vào toàn màn hình; Studio chỉ có "giả toàn màn hình" trong
iframe, nên nút hiện tại gần như vô tác dụng trên điện thoại.

- [x] Trên điện thoại, nút "Toàn màn hình" báo cho trang ngoài (postMessage). Trang ngoài ẩn
      phần đầu trang và cho iframe phủ kín màn hình (`position: fixed; inset: 0`).
- [x] Nút trên dock đổi thành "Thoát" khi đang ở chế độ tập trung; không có nút thoát thứ hai.
- [x] Không tự vào chế độ tập trung khi chọn công cụ.
- [x] Android: dùng Fullscreen API thật khi trình duyệt hỗ trợ (ẩn cả thanh địa chỉ).
      iPhone: chỉ phủ kín vùng hiển thị.
- [x] Người chỉ có quyền xem có thêm "Toàn màn hình" và "Ánh sáng" (hiện bị ẩn bởi
      `body.aruco-readonly`). Ánh sáng chỉ đổi trên máy họ, không lưu.

### GĐ4 — Xoay ngang

Khung chỉ cao khoảng 330–390px.

- [x] Dock chuyển sang dọc ở cạnh trái (52px, chỉ icon, nút 44×36px); vẫn giữ 3 nhóm và nút chuyển nhóm.
- [x] Bảng công cụ mở thành sheet bên phải, rộng khoảng 320px, cao toàn khung.
- [x] Điều hướng và cột Chụp ảnh / PDF / Lưu ở góc trên bên phải, không đè lên sheet.
- [x] Canvas trang ngoài cao `100svh − 64px` khi xoay, nằm dưới hàng nút sidebar.
- [x] Dải bảng thu gọn nằm góc dưới bên phải; dòng gợi ý lên giữa phía trên.

### GĐ5 — Văn bản và Ghi chú

- [x] Việt hóa nhãn còn tiếng Anh trong bảng cài đặt: "Surgical Marker Color", "Line Width",
      "Opacity", "Surface Offset", "Auto-Calc Area" và các nhãn tương tự.
- [x] Điện thoại: tạo hoặc sửa ghi chú mở ô nhập trong một sheet cố định ngay trên bàn phím ảo;
      nhãn trên mô hình chỉ hiển thị nội dung. Desktop giữ cách nhập ngay trên nhãn.
- [x] Kéo nhãn ghi chú bằng ngón tay: đường tạo ghi chú đã có xử lý cảm ứng; đường nạp dự án cũ
      gọi một hàm không tồn tại (`startDragAnnotation`), nay dùng chung `setupAnnotationDrag`.

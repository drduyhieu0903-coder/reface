# ArUco Clinical Workspace

Không gian làm việc để phục dựng khuôn mặt, xem và đánh giá kết quả quét. Các vai trò tài khoản không tự thiết lập quan hệ điều trị hoặc quyền xem hồ sơ của người khác.

## Language

**User**:
Một tài khoản của người sử dụng ứng dụng, có email và một role hiện tại.
_Avoid_: Patient record, API key

**Admin**:
User có trách nhiệm tạo tài khoản và cấp hoặc thay đổi role cho User.
_Avoid_: Doctor mặc định, tài khoản dùng chung

**Doctor**:
Role dành cho người thực hiện các workflow chuyên môn; tên role không tự chứng minh quan hệ điều trị với bất kỳ Patient nào.
_Avoid_: Admin, chủ sở hữu mọi ca khám

**Patient**:
Role tài khoản dành cho người sử dụng phía bệnh nhân; không đồng nghĩa một hồ sơ bệnh án hay một mô hình khuôn mặt cụ thể.
_Avoid_: Patient record, Reconstruction Job

**Reconstruction Job**:
Một yêu cầu xử lý video thành kết quả phục dựng, gắn với User tạo yêu cầu và một lần chạy cụ thể.
_Avoid_: Project chỉnh sửa, Patient

**Artifact**:
Một tệp đầu vào hoặc đầu ra gắn với Reconstruction Job, chẳng hạn video, mesh, texture hoặc báo cáo.
_Avoid_: Nội dung database, project hoàn chỉnh

**Camera Profile**:
Bộ thông số hiệu chuẩn camera do User quản lý, được chụp lại thành bản cố định khi dùng cho một Reconstruction Job.
_Avoid_: Preset chất lượng phục dựng, cấu hình tài khoản

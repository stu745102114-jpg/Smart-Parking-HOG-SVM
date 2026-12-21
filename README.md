# Smart Parking V1.2 · PKLot UFPR04
Phân loại 28 ô đỗ bằng HOG và SVM. Mô hình và kết quả tham chiếu được giữ từ bộ 1.000 ảnh của V1.1. Gói mã nguồn không kèm ảnh gốc.

## Chạy trên Windows
1. Giải nén vào thư mục mới. Sao chép nguyên thư mục `du_lieu/pklot_1000` từ V1.1 vào `du_lieu` của V1.2. Bên trong cần có `anh` và `nhan.json`. Nếu chỉ có ZIP dữ liệu thì bỏ qua bước sao chép.
2. Dùng Python 3.11 64-bit có Python Launcher. Mở `BAT_DAU.bat` và chọn 1 để tạo môi trường riêng và cài thư viện.
3. Chọn 2 để kiểm tra mô hình và ảnh. Nếu chưa có thư mục dữ liệu, dán đường dẫn tới `du_lieu.zip` khi được hỏi. Chương trình chỉ lấy `pklot_1000`. Nếu dữ liệu có sẵn bị lỗi, hãy sao lưu rồi chuyển thư mục đó ra ngoài trước khi nhập lại.
4. Chọn 4 để mở Streamlit tại http://127.0.0.1:8503. Chọn Kiểm thử hàng loạt → Test → 200 ảnh để đánh giá trọn tập. Mục 3 trong menu chạy Test bằng CMD. Mục 5 chạy kiểm thử mã nguồn.

## Google Colab
Để dùng Colab, đặt tên thư mục gốc của dự án là SMART_PARKING_V1.2 rồi nén cả thư mục. Đặt `SMART_PARKING_V1.2.zip` và `du_lieu.zip` ở thư mục gốc Drive của tôi. Mở notebook trong tai_lieu bằng Colab và chạy từ đầu. Chỉ dùng ZIP mã nguồn tin cậy. Kết quả huấn luyện mới được lưu vào SmartParking_Colab trên Drive, tách khỏi mô hình gốc. Báo cáo Word và ảnh gốc được lưu riêng. Dùng hướng dẫn này cho V1.2.

Nguồn ảnh [PKLot, Almeida và cộng sự](https://web.inf.ufpr.br/vri/databases/parking-lot-database/).

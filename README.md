
# SMART PARKING V1.2

## 1. Giới thiệu dự án

Dự án thuộc học phần Xử lý ảnh, xây dựng hệ thống nhận diện và xác định trạng thái các vị trí đỗ xe từ ảnh bãi đỗ xe.

Hệ thống sử dụng các kỹ thuật xử lý ảnh kết hợp với mô hình học máy HOG + SVM để phân loại vị trí đỗ xe thành hai trạng thái: còn trống và đã có xe.

## 2. Công nghệ sử dụng

- Python
- OpenCV
- HOG (Histogram of Oriented Gradients)
- SVM (Support Vector Machine)
- Scikit-learn
- NumPy, Pandas, Matplotlib
- Streamlit
- Google Colab

## 3. Chức năng chính

- Tiền xử lý ảnh và xác định vùng quan tâm (ROI).
- Trích xuất đặc trưng HOG.
- Huấn luyện mô hình SVM.
- Nhận diện trạng thái từng vị trí đỗ xe.
- Thống kê số vị trí trống và đã có xe.
- Xử lý ảnh đơn lẻ và hàng loạt.
- Kiểm thử và đánh giá mô hình.
- Xuất biểu đồ, bảng thống kê và ảnh đối chiếu kết quả.
- Hiển thị kết quả thông qua giao diện Streamlit.

## 4. Cấu trúc dự án

| Thành phần | Nội dung |
|---|---|
| `ma_nguon/` | Mã nguồn chương trình |
| `mo_hinh/` | Mô hình đã huấn luyện |
| `tai_lieu/` | Notebook huấn luyện |
| `ket_qua/` | Kết quả kiểm thử và đánh giá |
| `BAT_DAU.bat` | Khởi động chương trình trên Windows |
| `.gitignore` | Cấu hình loại trừ các tệp không cần thiết |
| `README.md` | Giới thiệu và hướng dẫn sử dụng |


## 5. Dữ liệu sử dụng

Dự án sử dụng bộ dữ liệu gồm 1.000 ảnh được lựa chọn từ bộ dữ liệu PKLot.

- Nguồn: PKLot – Almeida và cộng sự.
- Dữ liệu gốc: [PKLot Dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)
- Tải dữ liệu dự án: [SMART PARKING DATASET 1000](https://drive.google.com/file/d/1wqs6tuyXrlD3MTSzvFqtZ1pDutR5Zfrh/view?usp=drive_link)

### Hướng dẫn chuẩn bị dữ liệu

1. Tải tệp ZIP từ đường dẫn trên.
2. Giải nén vào thư mục gốc của dự án.
3. Đảm bảo thư mục `du_lieu/` nằm cùng cấp với `ma_nguon/`, `mo_hinh/` và `BAT_DAU.bat`.
4. Giữ nguyên cấu trúc dữ liệu sau khi giải nén.


## 6. Hướng dẫn sử dụng

1. Tải hoặc clone repository về máy.
2. Tải bộ dữ liệu và đặt vào thư mục theo cấu trúc yêu cầu của chương trình.
3. Cài đặt Python nếu máy chưa có.
4. Chạy tệp `BAT_DAU.bat`.
5. Cài đặt môi trường và các thư viện cần thiết.
6. Lựa chọn chức năng tương ứng trong menu chương trình.

## 7. Kết quả thực nghiệm

Kết quả kiểm thử được lưu trong thư mục `ket_qua/`, bao gồm:

- Bảng tổng hợp kết quả.
- Kết quả chi tiết theo ảnh và vị trí đỗ xe.
- Biểu đồ đánh giá mô hình.
- Ảnh đối chiếu kết quả dự đoán với nhãn thực tế.

## 8. Thành viên thực hiện

| Thành viên | Nhiệm vụ |
|---|---|
| Tuấn | Giao diện Streamlit, kiểm thử, đánh giá và tích hợp hệ thống |
| Mạnh | Xử lý ảnh và chuẩn bị dữ liệu ROI |
| Hưng | Huấn luyện mô hình HOG + SVM và xây dựng notebook |

## 9. Tài liệu tham khảo

- PKLot Dataset – Almeida và cộng sự.
- OpenCV Documentation.
- Scikit-learn Documentation.
- Streamlit Documentation.

# GA-TSP_Nhom6

Tối ưu lộ trình AGV trong kho (TSP) bằng GA, WOA và Hybrid GA-WOA.

```
pip install -r requirements.txt
python main.py --demo 30 --algo hybrid
```
Cách chạy

Yêu cầu Python 3.9 trở lên.
| Mục đích | Lệnh |
|---|---|
| Mở giao diện | python main.py |
| Chạy trên file TSPLIB |	python main.py --file data/eil51.tsp --algo hybrid |
| Chạy trên kho ngẫu nhiên | python main.py --demo 30 --algo hybrid |
| Kiểm thử | python test_runner.py |
| Benchmark lấy số liệu | python test_runner.py --mode bench --runs 30 |

--algo nhận ga, woa hoặc hybrid. Dữ liệu chuẩn nằm trong data/: eil51, berlin52, st70.

Cấu trúc
| File | Nội dung |
|---|---|
| main.py |	Điểm khởi chạy, chứa giao ước giữa các module |
| ga_solver.py | Thuật toán di truyền |
| woa_solver.py | Thuật toán cá voi rời rạc hóa |
| hybrid_solver.py | Mô hình lai GA-WOA |
| tsplib_reader.py | Đọc file TSPLIB |
| gui.py | Giao diện |
| test_runner.py | Kiểm thử và benchmark |

| File | Phụ trách |
|---|---|
| main.py, hybrid_solver.py | An Khang |
| ga_solver.py, gui.py | Hoàng Ân |
| woa_solver.py, tsplib_reader.py, test_gui_stub.py | Huyền Trang |
| test_runner.py, eil51, berlin52, st70 | Quốc Phong |

Giao ước giữa các module nằm ở đầu file `main.py`. Chỉ `main.py` có hàm main.
Mỗi người push lên nhánh riêng, không push thẳng vào `main`.

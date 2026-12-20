# GA-TSP_Nhom6

Tối ưu lộ trình AGV trong kho (TSP) bằng GA, WOA và Hybrid GA-WOA.

```
pip install -r requirements.txt
python main.py --demo 30 --algo hybrid
```

| File | Phụ trách |
|---|---|
| main.py, hybrid_solver.py | An Khang |
| ga_solver.py, gui.py | Hoàng Ân |
| woa_solver.py, tsplib_reader.py, test_gui_stub.py | Huyền Trang |
| test_runner.py, eil51, berlin52, st70 | Quốc Phong |

Giao ước giữa các module nằm ở đầu file `main.py`. Chỉ `main.py` có hàm main.
Mỗi người push lên nhánh riêng, không push thẳng vào `main`.

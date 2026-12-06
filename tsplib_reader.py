import math
import numpy as np

def read_tsplib(path):
    """Đọc file .tsp rồi trả về (toạ độ, ma trận khoảng cách)."""
    coords = []                 # danh sách (x, y) của từng thành phố
    dang_doc_toa_do = False     # False: đang ở phần đầu file, True: đang ở phần toạ độ

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()             # bỏ khoảng trắng hai đầu dòng

            if line == "" :                 # bỏ dòng trống
                continue
            if line == "EOF":               # hết file
                break
            if line.startswith("NODE_COORD_SECTION"):
                dang_doc_toa_do = True      # từ dòng sau trở đi là toạ độ
                continue

            if dang_doc_toa_do:
                # Dòng có dạng: "1 37 52" -> số thứ tự, x, y
                parts = line.split()
                x = float(parts[1])
                y = float(parts[2])
                coords.append((x, y))

    if len(coords) == 0:
        raise ValueError("Không đọc được toạ độ từ file " + path)

    coords = np.array(coords)
    dist = tinh_ma_tran_khoang_cach(coords)
    return coords, dist


def tinh_ma_tran_khoang_cach(coords):
    """dist[i][j] = khoảng cách Euclid giữa thành phố i và j (làm tròn kiểu TSPLIB)."""
    n = len(coords)
    dist = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            d = math.sqrt(dx * dx + dy * dy)
            dist[i][j] = int(d + 0.5)       # làm tròn gần nhất, giống chuẩn TSPLIB

    return dist

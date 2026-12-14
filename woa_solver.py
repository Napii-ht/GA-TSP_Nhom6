import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
#  cấu hình / kết quả
@dataclass
class WOAConfig:
    pop_size: int = 100          # số con cá voi
    max_iter: int = 500          # số vòng lặp
    b: float = 1.0               # hằng số hình xoắn ốc
    seed: Optional[int] = None   # cố định seed để chạy lại được kết quả


@dataclass
class WOAResult:
    best_tour: np.ndarray        # lộ trình tốt nhất (hoán vị 0..n-1)
    best_cost: float             # độ dài lộ trình tốt nhất
    history: List[float] = field(default_factory=list)   # best_cost sau mỗi vòng
    runtime: float = 0.0         # thời gian chạy (giây)


#  hàm phụ
def giai_ma(keys):
    """Khóa số thực -> lộ trình. Ví dụ [0.7, 0.1, 0.5] -> [1, 2, 0]."""
    return np.argsort(keys)


def do_dai_lo_trinh(tour, dist):
    """Tổng độ dài các cạnh, có quay về thành phố đầu tiên."""
    tong = 0.0
    n = len(tour)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]       # (i+1) % n: cạnh cuối nối về đỉnh đầu
        tong += dist[a][b]
    return tong


def cap_nhat_ca_voi(x, best, whales, a, b_xoan):
    """Tính vị trí mới cho MỘT con cá voi.

    x      : vị trí hiện tại của con cá voi này
    best   : vị trí của con tốt nhất
    whales : toàn bộ đàn (để chọn cá voi ngẫu nhiên)
    a      : giảm dần từ 2 về 0 theo thời gian
    """
    A = 2 * a * random.random() - a    ư # nằm trong [-a, a]
    C = 2 * random.random()             # nằm trong [0, 2]
    p = random.random()                 # xác suất chọn hành vi

    if p < 0.5:
        if abs(A) < 1:
            # Hành vi 1: BAO VÂY con mồi (đi về phía nghiệm tốt nhất) -> khai thác
            muc_tieu = best
        else:
            # Hành vi 2: TÌM KIẾM ngẫu nhiên (đi theo một cá voi bất kỳ) -> khám phá
            muc_tieu = random.choice(whales)
        khoang_cach = np.abs(C * muc_tieu - x)
        moi = muc_tieu - A * khoang_cach
    else:
        # Hành vi 3: TẤN CÔNG xoắn ốc quanh nghiệm tốt nhất
        l = random.uniform(-1, 1)
        khoang_cach = np.abs(best - x)
        moi = khoang_cach * math.exp(b_xoan * l) * math.cos(2 * math.pi * l) + best

    return np.clip(moi, 0.0, 1.0)       # giữ các khóa trong khoảng [0, 1]


# hàm chính
def solve(dist, config=None, callback=None):
    cfg = config or WOAConfig()
    dist = np.asarray(dist, dtype=float)
    n = len(dist)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1] or n < 3:
        raise ValueError("dist phải là ma trận vuông, kích thước >= 3")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    bat_dau = time.perf_counter()

    # Bước 1: tạo đàn cá voi ngẫu nhiên, mỗi con có n khóa trong [0, 1]
    whales = [np.random.random(n) for _ in range(cfg.pop_size)]

    # Bước 2: tìm con tốt nhất ban đầu
    best_keys = whales[0]
    best_tour = giai_ma(best_keys)
    best_cost = do_dai_lo_trinh(best_tour, dist)
    for x in whales:
        tour = giai_ma(x)
        cost = do_dai_lo_trinh(tour, dist)
        if cost < best_cost:
            best_keys, best_tour, best_cost = x.copy(), tour, cost

    history = []

    # Bước 3: lặp
    for t in range(cfg.max_iter):
        a = 2 * (1 - t / cfg.max_iter)      # giảm tuyến tính 2 -> 0

        for i in range(cfg.pop_size):
            whales[i] = cap_nhat_ca_voi(whales[i], best_keys, whales, a, cfg.b)

            tour = giai_ma(whales[i])
            cost = do_dai_lo_trinh(tour, dist)
            if cost < best_cost:            # tìm được lộ trình ngắn hơn
                best_keys, best_tour, best_cost = whales[i].copy(), tour, cost

        history.append(best_cost)
        if callback:
            callback(t, best_tour.copy(), best_cost)

    return WOAResult(best_tour, float(best_cost), history,
                     time.perf_counter() - bat_dau)

"""Mô hình lai Hybrid GA-WOA cho bài toán TSP. Phụ trách: An Khang.

Pha 1 (khám phá): WOA mã hóa khóa số thực, giải mã bằng xếp hạng (argsort).
Pha 2 (khai thác): quần thể của WOA được giải mã thành hoán vị rồi tiến hóa bằng GA.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np


@dataclass
class HybridConfig:
    pop_size: int = 100
    max_iter: int = 500
    woa_ratio: float = 0.3        # tỷ lệ số vòng lặp dành cho pha WOA
    b: float = 1.0                # hằng số đường xoắn ốc
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    tournament_size: int = 3
    elite_size: int = 2
    seed: Optional[int] = None

    def validate(self) -> None:
        if self.pop_size < 4:
            raise ValueError("pop_size phải >= 4")
        if self.max_iter < 1:
            raise ValueError("max_iter phải >= 1")
        if not 0.0 <= self.woa_ratio <= 1.0:
            raise ValueError("woa_ratio phải nằm trong [0, 1]")
        if not 0 <= self.elite_size < self.pop_size:
            raise ValueError("elite_size phải nằm trong [0, pop_size)")
        if not 1 <= self.tournament_size <= self.pop_size:
            raise ValueError("tournament_size phải nằm trong [1, pop_size]")


@dataclass
class SolverResult:
    best_tour: np.ndarray         # hoán vị các đỉnh 0..n-1
    best_cost: float
    history: List[float]          # chi phí tốt nhất sau mỗi vòng lặp
    runtime: float                # giây
    switch_iter: int              # số vòng lặp thuộc pha WOA


ProgressCallback = Callable[[int, np.ndarray, float], None]


def tour_costs(population: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Chiều dài chu trình khép kín của từng cá thể (mỗi hàng là một hoán vị)."""
    return dist[population, np.roll(population, -1, axis=1)].sum(axis=1)


def decode(keys: np.ndarray) -> np.ndarray:
    """Ranking-based mapping: thứ tự tăng dần của khóa là thứ tự ghé thăm."""
    return np.argsort(keys, axis=1, kind="stable")


def woa_step(keys: np.ndarray, best: np.ndarray, a: float, b: float,
             rng: np.random.Generator) -> np.ndarray:
    """Một vòng cập nhật WOA. A và C là vô hướng, sinh riêng cho mỗi cá thể."""
    n_whales = len(keys)
    new_keys = np.empty_like(keys)
    for i in range(n_whales):
        A = 2.0 * a * rng.random() - a
        C = 2.0 * rng.random()
        if rng.random() < 0.5:
            # |A| < 1: bao vây nghiệm tốt nhất; |A| >= 1: theo một cá thể ngẫu nhiên
            target = best if abs(A) < 1.0 else keys[rng.integers(n_whales)]
            new_keys[i] = target - A * np.abs(C * target - keys[i])
        else:
            l = rng.uniform(-1.0, 1.0)
            gap = np.abs(best - keys[i])
            new_keys[i] = gap * np.exp(b * l) * np.cos(2.0 * np.pi * l) + best
    return np.clip(new_keys, 0.0, 1.0)


def order_crossover(p1: np.ndarray, p2: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Order Crossover (OX): giữ một đoạn của p1, điền phần còn lại theo thứ tự của p2."""
    n = len(p1)
    i, j = np.sort(rng.choice(n + 1, size=2, replace=False))
    used = np.zeros(n, dtype=bool)
    used[p1[i:j]] = True
    order = np.concatenate((p2[j:], p2[:j]))
    rest = order[~used[order]]
    child = np.empty(n, dtype=p1.dtype)
    child[i:j] = p1[i:j]
    tail = n - j
    child[j:] = rest[:tail]
    child[:i] = rest[tail:]
    return child


def inversion_mutation(tour: np.ndarray, rng: np.random.Generator) -> None:
    """Đảo ngược một đoạn ngẫu nhiên (sửa trực tiếp trên mảng)."""
    i, j = np.sort(rng.choice(len(tour) + 1, size=2, replace=False))
    tour[i:j] = tour[i:j][::-1].copy()


def ga_step(population: np.ndarray, costs: np.ndarray, cfg: HybridConfig,
            rng: np.random.Generator) -> np.ndarray:
    """Một thế hệ GA: giữ tinh hoa, chọn lọc giải đấu, OX và đột biến đảo ngược."""
    elite = np.argsort(costs, kind="stable")[:cfg.elite_size]
    children = [population[k].copy() for k in elite]

    def select() -> np.ndarray:
        idx = rng.choice(len(population), size=cfg.tournament_size, replace=False)
        return population[idx[np.argmin(costs[idx])]]

    while len(children) < cfg.pop_size:
        p1, p2 = select(), select()
        if rng.random() < cfg.crossover_rate:
            child = order_crossover(p1, p2, rng)
        else:
            child = p1.copy()
        if rng.random() < cfg.mutation_rate:
            inversion_mutation(child, rng)
        children.append(child)
    return np.array(children)


def transfer_population(keys: np.ndarray, best_tour: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """Chuyển quần thể WOA sang GA: giải mã, thay cá thể trùng lặp, giữ nghiệm tốt nhất."""
    population = decode(keys)
    n = population.shape[1]
    seen = {best_tour.tobytes()}
    for i in range(1, len(population)):
        # số lần thử có giới hạn để không lặp vô hạn khi n rất nhỏ
        for _ in range(20):
            if population[i].tobytes() not in seen:
                break
            population[i] = rng.permutation(n)
        seen.add(population[i].tobytes())
    population[0] = best_tour
    return population


def solve(dist: np.ndarray, config: Optional[HybridConfig] = None,
          callback: Optional[ProgressCallback] = None) -> SolverResult:
    """Giải TSP bằng Hybrid GA-WOA.

    dist: ma trận khoảng cách n x n.
    callback(iteration, best_tour, best_cost): gọi sau mỗi vòng, dùng để vẽ trên GUI.
    """
    cfg = config or HybridConfig()
    cfg.validate()
    dist = np.asarray(dist, dtype=float)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1] or len(dist) < 3:
        raise ValueError("dist phải là ma trận vuông, kích thước >= 3")

    rng = np.random.default_rng(cfg.seed)
    start = time.perf_counter()
    n = len(dist)
    woa_iters = int(round(cfg.max_iter * cfg.woa_ratio))

    keys = rng.random((cfg.pop_size, n))
    population = decode(keys)
    costs = tour_costs(population, dist)
    k = int(np.argmin(costs))
    best_keys, best_tour, best_cost = keys[k].copy(), population[k].copy(), float(costs[k])
    history: List[float] = []

    def record(iteration: int, pop: np.ndarray, pop_costs: np.ndarray) -> bool:
        nonlocal best_tour, best_cost
        k = int(np.argmin(pop_costs))
        improved = pop_costs[k] < best_cost
        if improved:
            best_tour, best_cost = pop[k].copy(), float(pop_costs[k])
        history.append(best_cost)
        if callback:
            sample_tours = [pop[idx].copy() for idx in range(min(6, len(pop)))]
            try:
                callback(iteration, best_tour.copy(), best_cost, sample_tours)
            except TypeError:
                callback(iteration, best_tour.copy(), best_cost)
        return bool(improved)

    # Pha 1: WOA
    for t in range(woa_iters):
        a = 2.0 * (1.0 - t / woa_iters)
        keys = woa_step(keys, best_keys, a, cfg.b, rng)
        population = decode(keys)
        costs = tour_costs(population, dist)
        if record(t, population, costs):
            best_keys = keys[int(np.argmin(costs))].copy()

    # Pha 2: GA
    if woa_iters < cfg.max_iter:
        population = transfer_population(keys, best_tour, rng)
        costs = tour_costs(population, dist)
        for t in range(woa_iters, cfg.max_iter):
            population = ga_step(population, costs, cfg, rng)
            costs = tour_costs(population, dist)
            record(t, population, costs)

    return SolverResult(best_tour, best_cost, history,
                        time.perf_counter() - start, woa_iters)

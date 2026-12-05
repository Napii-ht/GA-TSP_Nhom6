"""Khung GA cho TSP một AGV. Trạm 0 là điểm xuất phát và kết thúc.

Ba toán tử _select_parent, _order_crossover và _invert dành cho bước cài đặt
tiếp theo. Có thể dùng generations=0 để kiểm tra dữ liệu bàn giao từ WOA.

Ví dụ với khoảng cách Manhattan (mét) và lộ trình đi qua bốn kệ:

>>> distances = ((0, 2, 6, 4, 2), (2, 0, 4, 6, 4), (6, 4, 0, 2, 4),
...              (4, 6, 2, 0, 2), (2, 4, 4, 2, 0))
>>> solver = GASolver(distances, GAConfig(population_size=2, tournament_size=2, generations=0))
>>> result = solver.solve([(1, 3, 2, 4), (1, 2, 3, 4)])
>>> result.best_route, result.best_distance
((0, 1, 2, 3, 4, 0), 12)
"""

from dataclasses import dataclass
from math import isfinite
from operator import index
from random import Random
from typing import Optional, Sequence, Tuple


Chromosome = Tuple[int, ...]  # Chỉ chứa các trạm phục vụ, không chứa trạm 0.


@dataclass(frozen=True)
class GAConfig:
    """Các giá trị mặc định là điểm bắt đầu cho thực nghiệm."""

    population_size: int = 50
    generations: int = 100
    tournament_size: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    seed: Optional[int] = None


@dataclass(frozen=True)
class GAResult:
    """Dữ liệu cho GUI. history[t] là quãng đường tốt nhất đến thế hệ t."""

    best_route: Tuple[int, ...]  # Chu trình đầy đủ (0, ..., 0).
    best_distance: float
    history: Tuple[float, ...]  # Phần tử 0 ứng với quần thể ban đầu.


class GASolver:
    """Nhận ma trận khoảng cách giữa các trạm, kể cả trạm 0."""

    def __init__(
        self, distance_matrix: Sequence[Sequence[float]], config: GAConfig = GAConfig()
    ) -> None:
        matrix = tuple(tuple(row) for row in distance_matrix)
        if len(matrix) < 2 or any(len(row) != len(matrix) for row in matrix):
            raise ValueError("Cần ma trận vuông gồm điểm xuất phát và ít nhất một kệ.")
        if any(not isfinite(d) or d < 0 for row in matrix for d in row):
            raise ValueError("Khoảng cách phải hữu hạn và không âm.")
        if not 2 <= config.tournament_size <= config.population_size:
            raise ValueError("Cỡ giải đấu phải từ 2 đến kích thước quần thể.")
        if config.generations < 0:
            raise ValueError("Số thế hệ phải không âm.")
        if not (0 <= config.crossover_rate <= 1 and 0 <= config.mutation_rate <= 1):
            raise ValueError("Xác suất lai và đột biến phải thuộc [0, 1].")
        self.distances = matrix
        self.stations = tuple(range(1, len(matrix)))
        self.config = config

    def _distance(self, chromosome: Chromosome) -> float:
        route = (0,) + chromosome + (0,)
        return sum(self.distances[a][b] for a, b in zip(route, route[1:]))

    def _initial_population(
        self, seeds: Optional[Sequence[Sequence[int]]], rng: Random
    ) -> list[Chromosome]:
        """Nhận các hoán vị WOA đã giải mã, bổ sung ngẫu nhiên đến đủ cỡ."""
        # index() cũng nhận các kiểu số nguyên từ NumPy khi WOA giải mã hoán vị.
        try:
            population = [] if seeds is None else [
                tuple(index(gene) for gene in route) for route in seeds
            ]
        except TypeError as exc:
            raise ValueError("Mã trạm bàn giao phải là số nguyên.") from exc
        if len(population) > self.config.population_size:
            raise ValueError("Số cá thể bàn giao vượt kích thước quần thể GA.")
        for route in population:
            if tuple(sorted(route)) != self.stations:
                raise ValueError("Cá thể bàn giao phải là hoán vị của các trạm 1..n.")
        while len(population) < self.config.population_size:
            population.append(tuple(rng.sample(self.stations, len(self.stations))))
        return population

    def _select_parent(
        self, population: Sequence[Chromosome], costs: Sequence[float], rng: Random
    ) -> Chromosome:
        """Lấy k chỉ số khác nhau và trả về cá thể có chi phí nhỏ nhất trong nhóm."""
        raise NotImplementedError("Cài đặt chọn lọc giải đấu.")

    def _order_crossover(
        self, first: Chromosome, second: Chromosome, rng: Random
    ) -> Chromosome:
        """OX tạo một con. Giữ đoạn của first, điền vòng theo thứ tự của second."""
        raise NotImplementedError("Cài đặt lai ghép thứ tự OX.")

    def _invert(self, child: Chromosome, rng: Random) -> Chromosome:
        """Đảo đoạn giữa hai vị trí đã chọn, kể cả hai đầu, rồi trả về hoán vị mới."""
        raise NotImplementedError("Cài đặt đột biến đảo đoạn.")

    def solve(
        self, initial_population: Optional[Sequence[Sequence[int]]] = None
    ) -> GAResult:
        """Chạy GA độc lập hoặc tiếp nhận quần thể WOA qua initial_population."""
        cfg = self.config
        rng = Random(cfg.seed)
        population = self._initial_population(initial_population, rng)
        costs = [self._distance(route) for route in population]
        best = min(range(len(costs)), key=costs.__getitem__)
        history = [costs[best]]

        for _ in range(cfg.generations):
            next_population = [population[best]]  # Giữ nguyên một cá thể tinh hoa.
            while len(next_population) < cfg.population_size:
                child = self._select_parent(population, costs, rng)
                if len(child) >= 2 and rng.random() < cfg.crossover_rate:
                    partner = self._select_parent(population, costs, rng)
                    child = self._order_crossover(child, partner, rng)
                if len(child) >= 2 and rng.random() < cfg.mutation_rate:
                    child = self._invert(child, rng)
                next_population.append(child)
            population = next_population
            costs = [self._distance(route) for route in population]
            best = min(range(len(costs)), key=costs.__getitem__)
            history.append(costs[best])

        return GAResult((0,) + population[best] + (0,), costs[best], tuple(history))

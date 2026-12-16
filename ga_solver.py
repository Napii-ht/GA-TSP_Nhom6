"""GA cho TSP một AGV. Trạm 0 là điểm xuất phát và kết thúc."""
from dataclasses import dataclass
from itertools import accumulate
from math import hypot, isfinite
from operator import index
from random import Random
from time import perf_counter
from typing import Callable, Optional, Sequence, Tuple

import numpy as np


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
    selection: str = "tournament"  # tournament | roulette
    crossover: str = "ox"          # ox | pmx
    mutation: str = "inversion"    # inversion | swap


@dataclass(frozen=True)
class GAResult:
    """Dữ liệu cho GUI. history[t] là quãng đường tốt nhất đến thế hệ t."""

    best_route: Tuple[int, ...]  # Chu trình đầy đủ (0, ..., 0).
    best_distance: float
    history: Tuple[float, ...]  # Phần tử 0 ứng với quần thể ban đầu.
    runtime: float = 0.0

    @property
    def best_tour(self) -> np.ndarray:
        """Hoán vị gồm trạm 0 đúng một lần theo giao ước của main.py."""
        return np.array(self.best_route[:-1], dtype=int)

    @property
    def best_cost(self) -> float:
        return self.best_distance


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
        if config.population_size < 2:
            raise ValueError("Quần thể cần ít nhất hai cá thể.")
        if config.selection == "tournament" and not 2 <= config.tournament_size <= config.population_size:
            raise ValueError("Cỡ giải đấu phải từ 2 đến kích thước quần thể.")
        if config.generations < 0:
            raise ValueError("Số thế hệ phải không âm.")
        if not (0 <= config.crossover_rate <= 1 and 0 <= config.mutation_rate <= 1):
            raise ValueError("Xác suất lai và đột biến phải thuộc [0, 1].")
        self.distances = matrix
        self.stations = tuple(range(1, len(matrix)))
        self.config = config
        if config.selection not in ("tournament", "roulette"):
            raise ValueError("selection phải là tournament hoặc roulette.")
        if config.crossover not in ("pmx", "ox") or config.mutation not in ("inversion", "swap"):
            raise ValueError("Chọn crossover là pmx/ox và mutation là inversion/swap.")

    @classmethod
    def from_coordinates(cls, coordinates, config: GAConfig = GAConfig(), *, euc_2d=False):
        """Tạo ma trận Euclid từ các cặp (x, y), tùy chọn làm tròn cạnh TSPLIB."""
        points = [(float(x), float(y)) for x, y in coordinates]
        matrix = []
        for x, y in points:
            row = [hypot(x - u, y - v) for u, v in points]
            matrix.append([int(d + 0.5) for d in row] if euc_2d else row)
        return cls(matrix, config)

    @staticmethod
    def fitness(cost: float) -> float:
        """Điểm dùng cho vòng quay, xác định cả khi mọi kệ cùng tọa độ."""
        return 1.0 / (1.0 + cost)

    def _distance(self, chromosome: Chromosome) -> float:
        route = (0,) + chromosome + (0,)
        return sum(self.distances[a][b] for a, b in zip(route, route[1:]))

    def _initial_population(
        self, seeds: Optional[Sequence[Sequence[int]]], rng: Random
    ) -> list[Chromosome]:
        """Giữ các hoán vị bàn giao, thêm một tuyến láng giềng gần nhất nếu còn chỗ."""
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
        if len(population) < self.config.population_size:
            remaining = set(self.stations)
            current = 0
            greedy = []
            while remaining:
                current = min(remaining, key=lambda j: (self.distances[current][j], j))
                greedy.append(current)
                remaining.remove(current)
            population.append(tuple(greedy))
        while len(population) < self.config.population_size:
            population.append(tuple(rng.sample(self.stations, len(self.stations))))
        return population

    def _select_parent(
        self, population: Sequence[Chromosome], costs: Sequence[float], rng: Random,
        cumulative_weights=None
    ) -> Chromosome:
        if cumulative_weights is not None:
            return rng.choices(population, cum_weights=cumulative_weights, k=1)[0]
        candidates = rng.sample(range(len(population)), self.config.tournament_size)
        return population[min(candidates, key=costs.__getitem__)]

    def _order_crossover(
        self, first: Chromosome, second: Chromosome, rng: Random
    ) -> Chromosome:
        """OX tạo một con. Giữ đoạn của first, điền vòng theo thứ tự của second."""
        left, right = sorted(rng.sample(range(len(first)), 2))
        end = right + 1
        segment = first[left:end]
        used = set(segment)
        missing = [v for v in second[end:] + second[:end] if v not in used]
        tail_size = len(first) - end
        return tuple(missing[tail_size:]) + segment + tuple(missing[:tail_size])

    def _pmx(self, first: Chromosome, second: Chromosome, rng: Random) -> Chromosome:
        """Sao chép đoạn từ bố. Giải quyết xung đột ngoài đoạn bằng ánh xạ bố → mẹ."""
        left, right = sorted(rng.sample(range(len(first)), 2))
        end = right + 1
        mapping = dict(zip(first[left:end], second[left:end]))
        child = list(second)
        for pos, value in enumerate(second):
            if left <= pos < end:
                child[pos] = first[pos]
            else:
                while value in mapping:
                    value = mapping[value]
                child[pos] = value
        return tuple(child)

    def _invert(self, child: Chromosome, rng: Random) -> Chromosome:
        """Đảo đoạn giữa hai vị trí đã chọn, kể cả hai đầu, rồi trả về hoán vị mới."""
        left, right = sorted(rng.sample(range(len(child)), 2))
        return child[:left] + child[left:right + 1][::-1] + child[right + 1:]

    def _swap(self, child: Chromosome, rng: Random) -> Chromosome:
        i, j = rng.sample(range(len(child)), 2)
        genes = list(child)
        genes[i], genes[j] = genes[j], genes[i]
        return tuple(genes)

    def solve(
        self, initial_population: Optional[Sequence[Sequence[int]]] = None,
        callback: Optional[Callable[[int, np.ndarray, float], None]] = None,
    ) -> GAResult:
        """Chạy GA độc lập hoặc tiếp nhận quần thể WOA qua initial_population."""
        cfg = self.config
        start = perf_counter()
        cross = self._order_crossover if cfg.crossover == "ox" else self._pmx
        mutate = self._invert if cfg.mutation == "inversion" else self._swap
        rng = Random(cfg.seed)
        population = self._initial_population(initial_population, rng)
        costs = [self._distance(route) for route in population]
        best = min(range(len(costs)), key=costs.__getitem__)
        history = [costs[best]]

        for generation in range(cfg.generations):
            weights = None
            if cfg.selection == "roulette":
                weights = list(accumulate(self.fitness(cost) for cost in costs))
            next_population = [population[best]]  # Giữ nguyên một cá thể tinh hoa.
            while len(next_population) < cfg.population_size:
                child = self._select_parent(population, costs, rng, weights)
                if len(child) >= 2 and rng.random() < cfg.crossover_rate:
                    partner = self._select_parent(population, costs, rng, weights)
                    child = cross(child, partner, rng)
                if len(child) >= 2 and rng.random() < cfg.mutation_rate:
                    child = mutate(child, rng)
                next_population.append(child)
            population = next_population
            costs = [self._distance(route) for route in population]
            best = min(range(len(costs)), key=costs.__getitem__)
            history.append(costs[best])
            if callback is not None:
                sample_tours = [np.array((0,) + route, dtype=int) for route in population[:6]]
                try:
                    callback(generation, np.array((0,) + population[best]), costs[best], sample_tours)
                except TypeError:
                    callback(generation, np.array((0,) + population[best]), costs[best])

        return GAResult((0,) + population[best] + (0,), costs[best], tuple(history),
                        perf_counter() - start)


def solve(dist, config=None, callback=None) -> GAResult:
    """Điểm gọi từ main.py và GUI. dist là ma trận khoảng cách đã tính."""
    return GASolver(dist, config or GAConfig()).solve(callback=callback)

"""Điểm khởi chạy duy nhất của đồ án. Phụ trách: An Khang.

    python main.py                                        # mở giao diện (gui.py)
    python main.py --file data/eil51.tsp --algo hybrid    # chạy trên dòng lệnh
    python main.py --demo 30 --algo hybrid                # dữ liệu ngẫu nhiên, 30 trạm

Giao ước giữa các module:
    tsplib_reader.read_tsplib(path) -> (coords [n x 2], dist [n x n])
    <solver>.solve(dist, config=None, callback=None) -> đối tượng có
        best_tour, best_cost, history, runtime
    gui.run() -> mở cửa sổ giao diện
"""
from __future__ import annotations

import argparse
import importlib
import sys

import numpy as np

SOLVERS = {"ga": "ga_solver", "woa": "woa_solver", "hybrid": "hybrid_solver"}


def load_function(module_name: str, function_name: str):
    """Nạp hàm khi cần, để phần chưa viết xong không làm hỏng cả chương trình."""
    module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if function is None:
        sys.exit(f"{module_name}.py chưa có hàm {function_name}().")
    return function


def random_instance(n: int, seed: int):
    coords = np.random.default_rng(seed).uniform(0, 100, size=(n, 2))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    return coords, dist


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tối ưu lộ trình AGV (TSP)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", help="tập dữ liệu TSPLIB (.tsp)")
    source.add_argument("--demo", type=int, metavar="N", help="sinh ngẫu nhiên N trạm")
    parser.add_argument("--algo", choices=SOLVERS, default="hybrid")
    parser.add_argument("--seed", type=int, default=42, help="seed sinh dữ liệu demo")
    args = parser.parse_args(argv)
    if args.demo is not None and args.demo < 3:
        parser.error("--demo cần ít nhất 3 trạm")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.file is None and args.demo is None:
        load_function("gui", "run")()
        return

    if args.file:
        _, dist = load_function("tsplib_reader", "read_tsplib")(args.file)
    else:
        _, dist = random_instance(args.demo, args.seed)

    result = load_function(SOLVERS[args.algo], "solve")(dist)
    print(f"Thuật toán : {args.algo}")
    print(f"Số trạm    : {len(dist)}")
    print(f"Chi phí    : {result.best_cost:.2f}")
    print(f"Thời gian  : {result.runtime:.2f} s")
    print("Lộ trình   :", " -> ".join(str(int(i) + 1) for i in result.best_tour))


if __name__ == "__main__":
    main()

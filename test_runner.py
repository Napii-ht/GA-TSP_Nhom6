"""Chạy kiểm thử đơn vị, kiểm tra tích hợp và batch benchmark lấy số liệu. Phụ trách: Quốc Phong.

Cách sử dụng:
    python test_runner.py
    python test_runner.py --from-ref origin/nguyen-an
    python test_runner.py --mode bench --datasets eil51 berlin52 st70 --runs 30 --from-ref origin/nguyen-an
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import inspect
import io
import math
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
BENCHMARK_SPECS: Dict[str, Tuple[int, int]] = {
    "eil51": (51, 426),
    "berlin52": (52, 7542),
    "st70": (70, 675),
}


@dataclass
class LoadedModule:
    name: str
    module: types.ModuleType
    attr: Any
    source: str


def parse_tsplib_euc2d(path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc file TSPLIB chuẩn EUC_2D, trả về (coords [n x 2], dist [n x n])."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file TSPLIB: {file_path}")

    header: Dict[str, str] = {}
    nodes: Dict[int, Tuple[float, float]] = {}
    in_coords = False

    for raw_line in file_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "EOF":
            break
        if upper == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if in_coords:
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Dòng tọa độ không hợp lệ trong {file_path.name}: {line}")
            idx = int(parts[0])
            if idx in nodes:
                raise ValueError(f"Mã đỉnh {idx} bị trùng trong {file_path.name}")
            nodes[idx] = (float(parts[1]), float(parts[2]))
        else:
            fields = line.replace(":", " ", 1).split(maxsplit=1)
            if len(fields) == 2:
                header[fields[0].upper()] = fields[1].strip()

    tsp_type = header.get("TYPE", "").split()[0].upper() if header.get("TYPE") else ""
    edge_type = (
        header.get("EDGE_WEIGHT_TYPE", "").split()[0].upper()
        if header.get("EDGE_WEIGHT_TYPE")
        else ""
    )
    if tsp_type != "TSP":
        raise ValueError(f"{file_path.name}: TYPE phải là TSP (nhận được {tsp_type!r})")
    if edge_type != "EUC_2D":
        raise ValueError(f"{file_path.name}: EDGE_WEIGHT_TYPE phải là EUC_2D (nhận được {edge_type!r})")

    dim = int(header.get("DIMENSION", 0))
    if dim < 3 or sorted(nodes) != list(range(1, dim + 1)):
        raise ValueError(f"{file_path.name}: số đỉnh không khớp DIMENSION={dim}")

    coords = np.array([nodes[i] for i in range(1, dim + 1)], dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError(f"{file_path.name}: tọa độ chứa giá trị không hữu hạn")

    dx = coords[:, 0, None] - coords[None, :, 0]
    dy = coords[:, 1, None] - coords[None, :, 1]
    dist = np.floor(np.hypot(dx, dy) + 0.5)
    np.fill_diagonal(dist, 0.0)
    return coords, dist


def _load_module_from_git(module_name: str, ref: str) -> Optional[types.ModuleType]:
    """Đọc source <module_name>.py từ một Git ref vào bộ nhớ (read-only)."""
    proc = subprocess.run(
        ["git", "show", f"{ref}:{module_name}.py"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    mod = types.ModuleType(module_name)
    mod.__file__ = f"{ref}:{module_name}.py"
    exec(compile(proc.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


def load_module_attr(
    module_name: str,
    attr_name: str,
    fallback_refs: Sequence[str] = (),
) -> Optional[LoadedModule]:
    """Nạp thuộc tính từ module trong workspace, fallback read-only qua git ref nếu cần."""
    try:
        mod = importlib.import_module(module_name)
        mod = importlib.reload(mod)
        attr = getattr(mod, attr_name, None)
        if callable(attr):
            return LoadedModule(module_name, mod, attr, "workspace")
    except Exception:
        pass

    for ref in fallback_refs:
        try:
            mod = _load_module_from_git(module_name, ref)
        except Exception:
            mod = None
        if mod is not None:
            attr = getattr(mod, attr_name, None)
            if callable(attr):
                return LoadedModule(module_name, mod, attr, f"git:{ref}")
    return None


def compute_tour_cost(tour: Sequence[int] | np.ndarray, dist: np.ndarray) -> float:
    """Tính tổng chiều dài chu trình khép kín theo ma trận dist."""
    arr = np.asarray(tour, dtype=int).ravel()
    return float(dist[arr, np.roll(arr, -1)].sum())


def validate_solver_result(
    result: Any,
    dist: np.ndarray,
    expected_min_history: int = 1,
) -> None:
    """Kiểm tra kết quả trả về tuân thủ đúng giao ước của main.py."""
    for field in ("best_tour", "best_cost", "history", "runtime"):
        if not hasattr(result, field):
            raise AssertionError(f"Kết quả thiếu thuộc tính bắt buộc '{field}'")

    n = len(dist)
    tour = np.asarray(result.best_tour)
    if tour.ndim != 1 or len(tour) != n:
        raise AssertionError(f"best_tour có shape {tour.shape}, kỳ vọng ({n},)")

    tour_ints = [int(x) for x in tour]
    if set(tour_ints) != set(range(n)):
        raise AssertionError("best_tour không phải hoán vị hợp lệ của 0..n-1")

    recomputed = compute_tour_cost(tour_ints, dist)
    best_cost = float(result.best_cost)
    if not math.isfinite(best_cost):
        raise AssertionError(f"best_cost không hữu hạn: {best_cost}")
    if not math.isclose(best_cost, recomputed, rel_tol=1e-6, abs_tol=1e-6):
        raise AssertionError(f"best_cost={best_cost} không khớp tổng cạnh={recomputed}")

    history = [float(x) for x in result.history]
    if len(history) < expected_min_history:
        raise AssertionError(f"history có {len(history)} phần tử, kỳ vọng >= {expected_min_history}")
    if not all(math.isfinite(x) for x in history):
        raise AssertionError("history chứa giá trị không hữu hạn")
    for prev, curr in zip(history, history[1:]):
        if curr > prev + 1e-9:
            raise AssertionError(f"history tăng bất thường: {prev} -> {curr}")
    if not math.isclose(history[-1], best_cost, rel_tol=1e-6, abs_tol=1e-6):
        raise AssertionError(f"history[-1]={history[-1]} không khớp best_cost={best_cost}")

    runtime = float(result.runtime)
    if not math.isfinite(runtime) or runtime < 0.0:
        raise AssertionError(f"runtime không hợp lệ: {runtime}")


def _build_by_signature(cls: Any, mapping: Dict[str, Any]) -> Any:
    sig = inspect.signature(cls)
    kwargs = {name: value for name, value in mapping.items() if name in sig.parameters}
    return cls(**kwargs)


def build_solver_config(
    algo_key: str,
    mod: types.ModuleType,
    pop_size: int,
    max_iter: int,
    seed: Optional[int],
    woa_ratio: float = 0.3,
    extra: Optional[Dict[str, Any]] = None,
) -> Any:
    """Tạo đối tượng Config phù hợp cho từng module solver."""
    extra = extra or {}
    if algo_key == "hybrid":
        cfg_cls = getattr(mod, "HybridConfig", None)
        if cfg_cls is None:
            return None
        return cfg_cls(
            pop_size=pop_size,
            max_iter=max_iter,
            woa_ratio=woa_ratio,
            seed=seed,
            **extra,
        )

    if algo_key == "ga":
        cfg_cls = getattr(mod, "GAConfig", None)
        if cfg_cls is None:
            return None
        return cfg_cls(
            population_size=pop_size,
            generations=max_iter,
            seed=seed,
            **extra,
        )

    if algo_key == "woa":
        for cls_name in ("WOAConfig", "Config"):
            cfg_cls = getattr(mod, cls_name, None)
            if callable(cfg_cls):
                candidate_args = {
                    "pop_size": pop_size,
                    "population_size": pop_size,
                    "n_whales": pop_size,
                    "max_iter": max_iter,
                    "iterations": max_iter,
                    "n_iter": max_iter,
                    "seed": seed,
                    **extra,
                }
                return _build_by_signature(cfg_cls, candidate_args)
        return None

    raise ValueError(f"Không hỗ trợ thuật toán: {algo_key}")


def _euc2d_matrix(coords: Sequence[Tuple[float, float]], euc_2d: bool = False) -> np.ndarray:
    pts = np.asarray(coords, dtype=float)
    dx = pts[:, 0, None] - pts[None, :, 0]
    dy = pts[:, 1, None] - pts[None, :, 1]
    dist = np.hypot(dx, dy)
    if euc_2d:
        dist = np.floor(dist + 0.5)
    np.fill_diagonal(dist, 0.0)
    return dist


class TestReporter:
    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0
        self.failed = 0

    def run_case(self, label: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            self.failed += 1
            print(f"[FAIL] {label}: {exc}")
        else:
            self.passed += 1
            print(f"[PASS] {label}")

    def skip(self, label: str, reason: str) -> None:
        self.skipped += 1
        print(f"[SKIP] {label}: {reason}")

    def summary(self) -> int:
        print(
            f"\nTổng kết kiểm thử: {self.passed} PASS | {self.skipped} SKIP | {self.failed} FAIL"
        )
        return 0 if self.failed == 0 else 1


def _run_solver_smoke_suite(
    reporter: TestReporter,
    algo_key: str,
    loaded: LoadedModule,
    eil51_dist: Optional[np.ndarray],
) -> None:
    solve_fn = loaded.attr
    tag = f"{loaded.name} ({loaded.source})"

    def test_rectangle_optimal() -> None:
        rect_dist = _euc2d_matrix([(0, 0), (0, 3), (4, 3), (4, 0)], euc_2d=True)
        cfg = build_solver_config(algo_key, loaded.module, pop_size=20, max_iter=30, seed=7)
        res = solve_fn(rect_dist, cfg) if cfg is not None else solve_fn(rect_dist)
        validate_solver_result(res, rect_dist)
        if res.best_cost < 14.0 - 1e-6:
            raise AssertionError(f"Chi phí nhỏ hơn tối ưu lý thuyết 14.0: {res.best_cost}")

    def test_small_instances_and_callback() -> None:
        rng = np.random.default_rng(123)
        for n in (5, 12):
            pts = rng.uniform(0, 100, size=(n, 2))
            dist = _euc2d_matrix(pts)
            seen_calls: List[int] = []

            def cb(iteration: int, tour: np.ndarray, cost: float) -> None:
                seen_calls.append(int(iteration))
                arr = np.asarray(tour, dtype=int)
                if len(arr) != n or set(int(x) for x in arr) != set(range(n)):
                    raise AssertionError(f"Callback nhận tour không hợp lệ ở vòng {iteration}")
                if not math.isfinite(float(cost)):
                    raise AssertionError(f"Callback nhận cost không hữu hạn ở vòng {iteration}")

            cfg = build_solver_config(algo_key, loaded.module, pop_size=12, max_iter=10, seed=42)
            res = solve_fn(dist, cfg, callback=cb)
            validate_solver_result(res, dist)
            if not seen_calls:
                raise AssertionError("Callback không được gọi lần nào")

    reporter.run_case(f"{tag} - Bài toán hình chữ nhật 4 trạm", test_rectangle_optimal)
    reporter.run_case(f"{tag} - Bài toán nhỏ n=5, n=12 & callback", test_small_instances_and_callback)

    if eil51_dist is not None:
        def test_eil51_smoke() -> None:
            cfg = build_solver_config(algo_key, loaded.module, pop_size=20, max_iter=20, seed=42)
            res = solve_fn(eil51_dist, cfg)
            validate_solver_result(res, eil51_dist)

        reporter.run_case(f"{tag} - Chạy smoke trên data/eil51.tsp", test_eil51_smoke)


def _run_ga_specific_tests(reporter: TestReporter, loaded: LoadedModule) -> None:
    ga_mod = loaded.module
    ga_cls = getattr(ga_mod, "GASolver", None)
    ga_cfg = getattr(ga_mod, "GAConfig", None)
    if ga_cls is None or ga_cfg is None:
        return

    def test_operator_variants() -> None:
        dist = _euc2d_matrix(np.random.default_rng(9).uniform(0, 100, size=(10, 2)))
        for selection in ("tournament", "roulette"):
            for crossover in ("ox", "pmx"):
                for mutation in ("inversion", "swap"):
                    cfg = ga_cfg(
                        population_size=12,
                        generations=5,
                        selection=selection,
                        crossover=crossover,
                        mutation=mutation,
                        seed=11,
                    )
                    res = ga_cls(dist, cfg).solve()
                    validate_solver_result(res, dist, expected_min_history=6)

    def test_initial_population_handoff() -> None:
        dist = _euc2d_matrix(np.random.default_rng(15).uniform(0, 100, size=(6, 2)))
        handoff = [np.array([1, 2, 3, 4, 5]), (5, 4, 3, 2, 1)]
        cfg = ga_cfg(population_size=8, generations=4, seed=5)
        res = ga_cls(dist, cfg).solve(initial_population=handoff)
        validate_solver_result(res, dist, expected_min_history=5)

    reporter.run_case("ga_solver - Đủ tổ hợp selection/crossover/mutation", test_operator_variants)
    reporter.run_case("ga_solver - Tiếp nhận initial_population từ WOA", test_initial_population_handoff)


def _run_hybrid_specific_tests(reporter: TestReporter, loaded: LoadedModule) -> None:
    hy_mod = loaded.module
    hy_cfg = getattr(hy_mod, "HybridConfig", None)
    if hy_cfg is None:
        return

    def test_three_woa_ratios() -> None:
        dist = _euc2d_matrix(np.random.default_rng(21).uniform(0, 100, size=(10, 2)))
        for ratio, expected_switch in ((0.0, 0), (0.3, 3), (1.0, 10)):
            cfg = hy_cfg(pop_size=12, max_iter=10, woa_ratio=ratio, seed=42)
            res = loaded.attr(dist, cfg)
            validate_solver_result(res, dist, expected_min_history=10)
            if res.switch_iter != expected_switch:
                raise AssertionError(
                    f"ratio={ratio}: switch_iter={res.switch_iter}, kỳ vọng {expected_switch}"
                )

    reporter.run_case("hybrid_solver - Kiểm tra 3 pha woa_ratio (0.0, 0.3, 1.0)", test_three_woa_ratios)


@contextlib.contextmanager
def _temporary_modules(modules: Dict[str, types.ModuleType]):
    saved: Dict[str, Optional[types.ModuleType]] = {}
    for name, mod in modules.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def run_tests(fallback_refs: Sequence[str] = ()) -> int:
    reporter = TestReporter()
    print("=== 1. KIỂM TRA DỮ LIỆU TSPLIB & tsplib_reader.py ===")

    parsed_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, (expected_dim, _) in BENCHMARK_SPECS.items():
        tsp_path = DATA_DIR / f"{name}.tsp"

        def check_tsp(p: Path = tsp_path, dim: int = expected_dim, ds_name: str = name) -> None:
            coords, dist = parse_tsplib_euc2d(p)
            if coords.shape != (dim, 2) or dist.shape != (dim, dim):
                raise AssertionError(f"Kích thước không khớp: {coords.shape}, {dist.shape}")
            if not np.allclose(dist, dist.T):
                raise AssertionError("Ma trận khoảng cách EUC_2D không đối xứng")
            if not np.allclose(np.diag(dist), 0.0):
                raise AssertionError("Đường chéo ma trận khoảng cách phải bằng 0")
            parsed_datasets[ds_name] = (coords, dist)

        reporter.run_case(f"Dữ liệu data/{name}.tsp (n={expected_dim})", check_tsp)

    reader_loaded = load_module_attr("tsplib_reader", "read_tsplib", fallback_refs)
    if reader_loaded is None:
        reporter.skip("tsplib_reader.read_tsplib", "Chưa cài đặt hàm read_tsplib() trong tsplib_reader.py")
    else:
        for name, (exp_coords, exp_dist) in parsed_datasets.items():
            tsp_path = DATA_DIR / f"{name}.tsp"

            def check_reader(p: Path = tsp_path, ec: np.ndarray = exp_coords, ed: np.ndarray = exp_dist) -> None:
                coords, dist = reader_loaded.attr(str(p))
                coords_arr = np.asarray(coords, dtype=float)
                dist_arr = np.asarray(dist, dtype=float)
                if not np.allclose(coords_arr, ec):
                    raise AssertionError("Tọa độ trả về từ read_tsplib không khớp chuẩn TSPLIB")
                if not np.allclose(dist_arr, ed):
                    raise AssertionError("Ma trận dist trả về từ read_tsplib không khớp EUC_2D")

            reporter.run_case(f"tsplib_reader.read_tsplib({name}.tsp) [{reader_loaded.source}]", check_reader)

    print("\n=== 2. KIỂM TRA CÁC SOLVER (GA / WOA / HYBRID) ===")
    eil51_dist = parsed_datasets["eil51"][1] if "eil51" in parsed_datasets else None
    loaded_solvers: Dict[str, LoadedModule] = {}

    for algo_key, mod_name in (("ga", "ga_solver"), ("woa", "woa_solver"), ("hybrid", "hybrid_solver")):
        loaded = load_module_attr(mod_name, "solve", fallback_refs)
        if loaded is None:
            reporter.skip(f"{mod_name}.solve", f"Chưa cài đặt hàm solve() trong {mod_name}.py")
            continue
        loaded_solvers[algo_key] = loaded
        _run_solver_smoke_suite(reporter, algo_key, loaded, eil51_dist)
        if algo_key == "ga":
            _run_ga_specific_tests(reporter, loaded)
        elif algo_key == "hybrid":
            _run_hybrid_specific_tests(reporter, loaded)

    print("\n=== 3. KIỂM TRA TÍCH HỢP main.py ===")
    try:
        main_mod = importlib.import_module("main")
        main_mod = importlib.reload(main_mod)
    except Exception as exc:
        reporter.run_case("Import main.py", lambda: (_ for _ in ()).throw(exc))
        return reporter.summary()

    def test_main_helpers() -> None:
        args = main_mod.parse_args(["--demo", "10", "--algo", "hybrid", "--seed", "7"])
        if args.demo != 10 or args.algo != "hybrid" or args.seed != 7:
            raise AssertionError(f"parse_args trả về sai: {args}")
        coords, dist = main_mod.random_instance(10, 7)
        if coords.shape != (10, 2) or dist.shape != (10, 10):
            raise AssertionError("random_instance trả về kích thước sai")

    reporter.run_case("main.parse_args & main.random_instance", test_main_helpers)

    for algo_key in ("ga", "woa", "hybrid"):
        if algo_key not in loaded_solvers:
            reporter.skip(f"main.main(--demo 8 --algo {algo_key})", f"{algo_key}_solver chưa sẵn sàng")
            continue
        solver_loaded = loaded_solvers[algo_key]

        def test_main_cli(ak: str = algo_key, sl: LoadedModule = solver_loaded) -> None:
            injected: Dict[str, types.ModuleType] = {}
            if sl.source != "workspace":
                injected[sl.name] = sl.module
            buf = io.StringIO()
            with _temporary_modules(injected), contextlib.redirect_stdout(buf):
                main_mod.main(["--demo", "8", "--algo", ak, "--seed", "42"])
            output = buf.getvalue()
            for expected_text in (f"Thuật toán : {ak}", "Số trạm    : 8", "Chi phí", "Lộ trình"):
                if expected_text not in output:
                    raise AssertionError(f"Đầu ra CLI thiếu '{expected_text}':\n{output}")

        reporter.run_case(f"main.main(--demo 8 --algo {algo_key}) [{solver_loaded.source}]", test_main_cli)

    return reporter.summary()


def _load_dataset_for_bench(
    name: str,
    reader_loaded: Optional[LoadedModule],
) -> Tuple[np.ndarray, Optional[int]]:
    tsp_path = DATA_DIR / f"{name}.tsp"
    if reader_loaded is not None:
        _, dist = reader_loaded.attr(str(tsp_path))
        dist_arr = np.asarray(dist, dtype=float)
    else:
        _, dist_arr = parse_tsplib_euc2d(tsp_path)
    opt = BENCHMARK_SPECS[name][1] if name in BENCHMARK_SPECS else None
    return dist_arr, opt


def _resolve_bench_targets(
    requested_algos: Sequence[str],
    fallback_refs: Sequence[str],
    pop_size: int,
    max_iter: int,
    woa_ratio: float,
) -> List[Tuple[str, LoadedModule, float, str]]:
    """Trả về danh sách (label, LoadedModule, ratio, config_key)."""
    loaded_map: Dict[str, Optional[LoadedModule]] = {
        "ga": load_module_attr("ga_solver", "solve", fallback_refs),
        "woa": load_module_attr("woa_solver", "solve", fallback_refs),
        "hybrid": load_module_attr("hybrid_solver", "solve", fallback_refs),
    }

    expanded: List[str] = []
    for item in requested_algos:
        if item == "all":
            expanded.extend(["ga", "woa", "hybrid"])
        elif item == "hybrid_all":
            expanded.extend(["hybrid_ga", "hybrid_woa", "hybrid"])
        else:
            expanded.append(item)

    targets: List[Tuple[str, LoadedModule, float, str]] = []
    seen_labels = set()
    for token in expanded:
        if token in seen_labels:
            continue
        if token in ("ga", "woa", "hybrid"):
            mod_info = loaded_map[token]
            if mod_info is None:
                print(f"[SKIP] Bỏ qua '{token}' vì {token}_solver.py chưa có hàm solve().")
                continue
            label = f"{token} ({mod_info.source})" if mod_info.source != "workspace" else token
            targets.append((label, mod_info, woa_ratio, token))
            seen_labels.add(token)
        elif token == "hybrid_ga":
            mod_info = loaded_map["hybrid"]
            if mod_info is None:
                print("[SKIP] Bỏ qua 'hybrid_ga' vì hybrid_solver.py chưa sẵn sàng.")
                continue
            targets.append((f"hybrid(rho=0) [{pop_size}/{max_iter}]", mod_info, 0.0, "hybrid"))
            seen_labels.add(token)
        elif token == "hybrid_woa":
            mod_info = loaded_map["hybrid"]
            if mod_info is None:
                print("[SKIP] Bỏ qua 'hybrid_woa' vì hybrid_solver.py chưa sẵn sàng.")
                continue
            targets.append((f"hybrid(rho=1) [{pop_size}/{max_iter}]", mod_info, 1.0, "hybrid"))
            seen_labels.add(token)
        else:
            raise ValueError(f"Thuật toán benchmark không hợp lệ: {token}")
    return targets


def run_benchmark(
    datasets: Sequence[str],
    algos: Sequence[str],
    runs: int,
    seed_start: int,
    pop_size: int,
    max_iter: int,
    woa_ratio: float,
    csv_path: Optional[str],
    fallback_refs: Sequence[str] = (),
) -> int:
    if runs < 1:
        raise ValueError("--runs phải >= 1")

    reader_loaded = load_module_attr("tsplib_reader", "read_tsplib", fallback_refs)
    targets = _resolve_bench_targets(algos, fallback_refs, pop_size, max_iter, woa_ratio)
    if not targets:
        print("Không có solver nào sẵn sàng để chạy benchmark.")
        return 1

    rows: List[Dict[str, Any]] = []
    print(
        f"Bắt đầu benchmark: datasets={list(datasets)}, runs={runs}, "
        f"pop={pop_size}, iters={max_iter}, woa_ratio={woa_ratio}"
    )
    header = (
        f"{'Dataset':<10} {'Opt':>6} {'Algorithm':<24} {'Runs':>4} "
        f"{'Best':>9} {'GapB(%)':>8} {'Avg':>10} {'GapA(%)':>8} {'Std':>8} {'Time(s)':>8}"
    )
    print(header)
    print("-" * len(header))

    for ds_name in datasets:
        dist, opt = _load_dataset_for_bench(ds_name, reader_loaded)
        for label, loaded, ratio, cfg_key in targets:
            costs: List[float] = []
            times: List[float] = []
            for r in range(runs):
                seed = seed_start + r
                cfg = build_solver_config(
                    cfg_key,
                    loaded.module,
                    pop_size=pop_size,
                    max_iter=max_iter,
                    seed=seed,
                    woa_ratio=ratio,
                )
                result = loaded.attr(dist, cfg) if cfg is not None else loaded.attr(dist)
                validate_solver_result(result, dist)
                costs.append(float(result.best_cost))
                times.append(float(result.runtime))

            best_val = float(np.min(costs))
            avg_val = float(np.mean(costs))
            std_val = float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0
            avg_time = float(np.mean(times))
            gap_best = ((best_val - opt) / opt * 100.0) if opt else None
            gap_avg = ((avg_val - opt) / opt * 100.0) if opt else None

            opt_str = str(opt) if opt is not None else "-"
            gb_str = f"{gap_best:.2f}" if gap_best is not None else "-"
            ga_str = f"{gap_avg:.2f}" if gap_avg is not None else "-"
            print(
                f"{ds_name:<10} {opt_str:>6} {label:<24} {runs:>4} "
                f"{best_val:>9.2f} {gb_str:>8} {avg_val:>10.2f} {ga_str:>8} "
                f"{std_val:>8.2f} {avg_time:>8.3f}"
            )
            rows.append(
                {
                    "dataset": ds_name,
                    "opt": opt if opt is not None else "",
                    "algorithm": label,
                    "runs": runs,
                    "pop_size": pop_size,
                    "max_iter": max_iter,
                    "best_cost": f"{best_val:.4f}",
                    "gap_best_pct": f"{gap_best:.4f}" if gap_best is not None else "",
                    "avg_cost": f"{avg_val:.4f}",
                    "gap_avg_pct": f"{gap_avg:.4f}" if gap_avg is not None else "",
                    "std_dev": f"{std_val:.4f}",
                    "avg_runtime_s": f"{avg_time:.4f}",
                }
            )

    if csv_path:
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nĐã xuất bảng số liệu CSV: {out_path}")

    return 0


def parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử và chạy batch benchmark cho đồ án GA-WOA TSP"
    )
    parser.add_argument(
        "--mode",
        choices=("test", "bench"),
        default="test",
        help="test: chạy unit test & tích hợp; bench: chạy batch benchmark lấy số liệu",
    )
    parser.add_argument(
        "--from-ref",
        action="append",
        default=[],
        help="Git ref để nạp read-only module từ nhánh khác nếu nhánh hiện tại chưa có (vd: origin/nguyen-an)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["eil51", "berlin52", "st70"],
        help="Danh sách tập dữ liệu TSPLIB trong data/",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["all"],
        choices=("all", "ga", "woa", "hybrid", "hybrid_ga", "hybrid_woa", "hybrid_all"),
        help="Thuật toán cần chạy trong chế độ bench",
    )
    parser.add_argument("--runs", type=int, default=30, help="Số lượt chạy lặp mỗi cấu hình")
    parser.add_argument("--seed-start", type=int, default=0, help="Seed bắt đầu")
    parser.add_argument("--pop", type=int, default=100, help="Kích thước quần thể")
    parser.add_argument("--iters", type=int, default=500, help="Số vòng lặp / thế hệ")
    parser.add_argument("--woa-ratio", type=float, default=0.3, help="Tỷ lệ pha WOA cho Hybrid")
    parser.add_argument("--csv", help="Đường dẫn file CSV xuất kết quả benchmark")
    return parser.parse_args(argv)


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_cli_args(argv)
    if args.mode == "test":
        return run_tests(fallback_refs=args.from_ref)
    return run_benchmark(
        datasets=args.datasets,
        algos=args.algos,
        runs=args.runs,
        seed_start=args.seed_start,
        pop_size=args.pop,
        max_iter=args.iters,
        woa_ratio=args.woa_ratio,
        csv_path=args.csv,
        fallback_refs=args.from_ref,
    )


if __name__ == "__main__":
    raise SystemExit(run_cli())

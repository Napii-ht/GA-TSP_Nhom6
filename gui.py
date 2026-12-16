"""Form điều phối một AGV. Khởi chạy bằng python main.py."""
from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import ga_solver
import hybrid_solver
import tsplib_reader


TEAL = "#087e79"
INK = "#163247"
MUTED = "#546979"
PAPER = "#f3f6f7"
ALGORITHMS = ("GA", "WOA", "Hybrid")


def load_tsp(path):
    """Ưu tiên bộ đọc nhóm. Bản dự phòng hỗ trợ TSP đối xứng EUC_2D."""
    reader = getattr(tsplib_reader, "read_tsplib", None)
    if reader is not None:
        xy, dist = reader(path)
    else:
        header, nodes = {}, {}
        in_coords = False
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.upper() == "EOF":
                break
            if not line:
                continue
            if line.upper() == "NODE_COORD_SECTION":
                in_coords = True
            elif in_coords:
                idx, x, y = line.split()
                idx = int(idx)
                if idx in nodes:
                    raise ValueError(f"Mã trạm {idx} xuất hiện hai lần.")
                nodes[idx] = (float(x), float(y))
            else:
                fields = line.replace(":", " ", 1).split(maxsplit=1)
                if len(fields) == 2:
                    header[fields[0].upper()] = fields[1].strip()
        if header.get("TYPE") != "TSP" or header.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
            raise ValueError("Bộ đọc hiện tại hỗ trợ TSP có EDGE_WEIGHT_TYPE = EUC_2D.")
        count = int(header.get("DIMENSION", 0))
        if count < 3 or sorted(nodes) != list(range(1, count + 1)):
            raise ValueError("Số trạm hoặc mã trạm không khớp DIMENSION.")
        xy = np.array([nodes[i] for i in range(1, count + 1)])
        dx = xy[:, 0, None] - xy[:, 0]
        dy = xy[:, 1, None] - xy[:, 1]
        dist = np.floor(np.hypot(dx, dy) + 0.5)
    xy, dist = np.asarray(xy, dtype=float), np.asarray(dist, dtype=float)
    n = len(xy)
    if (xy.shape != (n, 2) or n < 3 or dist.shape != (n, n)
            or not np.isfinite(xy).all() or not np.isfinite(dist).all() or (dist < 0).any()):
        raise ValueError("Cần ít nhất ba trạm, tọa độ hữu hạn và ma trận khoảng cách hợp lệ.")
    return xy, dist


def configure(algo, values):
    try:
        size, rounds = int(values["pop"]), int(values["iters"])
        seed = int(values["seed"]) if values["seed"].strip() else None
    except ValueError as exc:
        raise ValueError("Quần thể, số vòng và seed phải là số nguyên.") from exc
    if size < 4 or rounds < 1 or (seed is not None and seed < 0):
        raise ValueError("Cần quần thể ≥ 4, số vòng ≥ 1 và seed không âm (hoặc để trống).")
    def rate(key, label):
        try:
            return float(values[key].replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"{label} cần một số thập phân từ 0 đến 1.") from exc

    pc, pm = (.9, .1) if algo == "WOA" else (rate("pc", "Xác suất lai"),
                                              rate("pm", "Xác suất đột biến"))
    if not (0 <= pc <= 1 and 0 <= pm <= 1):
        raise ValueError("Xác suất lai và đột biến phải nằm trong [0, 1].")
    if algo == "GA":
        return ga_solver.solve, ga_solver.GAConfig(
            population_size=size, generations=rounds, seed=seed, crossover_rate=pc,
            mutation_rate=pm, crossover=values["cross"])
    ratio = 1.0 if algo == "WOA" else rate("ratio", "Tỷ lệ vòng WOA")
    if not 0 <= ratio <= 1:
        raise ValueError("Tỷ lệ vòng WOA phải nằm trong [0, 1].")
    return hybrid_solver.solve, hybrid_solver.HybridConfig(
        pop_size=size, max_iter=rounds, seed=seed, woa_ratio=ratio,
        crossover_rate=pc, mutation_rate=pm)


class WarehouseForm:
    def __init__(self, root):
        self.root = root
        root.title("Điều phối AGV")
        root.geometry("1160x720")
        root.minsize(880, 620)
        root.configure(bg=PAPER)
        self.queue = Queue()
        self.cancel = Event()
        self.busy = False
        self.poll_id = None
        self.values, self.fields = {}, {}
        self.algorithm = tk.StringVar(value="GA")
        self.status = tk.StringVar(value="Sẵn sàng")
        self.dataset = tk.StringVar()
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=PAPER)
        style.configure("TRadiobutton", background=PAPER, foreground=INK)
        style.configure("TLabel", background=PAPER, foreground=INK)
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Run.TButton", background=TEAL, foreground="white", padding=8)
        style.map("Run.TButton", background=[("active", "#095f5b"), ("disabled", "#748989")])
        style.configure("Horizontal.TProgressbar", background=TEAL)

        top = tk.Frame(root, bg=INK, padx=20, pady=11)
        top.pack(fill="x")
        tk.Label(top, text="Điều phối AGV", bg=INK, fg="white",
                 font=("Segoe UI", 19, "bold")).pack(side="left")
        tk.Label(top, textvariable=self.dataset, bg=INK, fg="#bbdcdf",
                 font=("Segoe UI", 11)).pack(side="right")
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        side = ttk.Frame(body, padding=(0, 0, 16, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Dữ liệu kho", style="Section.TLabel").pack(anchor="w")
        source = ttk.Frame(side)
        source.pack(fill="x", pady=(6, 16))
        self.open_btn = ttk.Button(source, text="Mở file .tsp", command=self.open_file)
        self.demo_btn = ttk.Button(source, text="Kho mẫu", command=self.demo)
        self.open_btn.pack(side="left")
        self.demo_btn.pack(side="left", padx=4)
        ttk.Label(side, text="Thuật toán", style="Section.TLabel").pack(anchor="w")
        group = ttk.Frame(side)
        group.pack(anchor="w", pady=(4, 14))
        self.radios = []
        for name in ALGORITHMS:
            btn = ttk.Radiobutton(group, text=name, value=name, variable=self.algorithm,
                                  command=self.update_controls)
            btn.pack(side="left")
            self.radios.append(btn)
        ttk.Label(side, text="Tham số", style="Section.TLabel").pack(anchor="w")
        params = ttk.Frame(side)
        params.pack(fill="x", pady=5)
        for row, (key, label, default) in enumerate([
                ("pop", "Quần thể", "50"), ("iters", "Số vòng", "100"),
                ("pc", "Xác suất lai", "0.9"), ("pm", "Xác suất đột biến", "0.1"),
                ("cross", "Phép lai GA", "ox"), ("ratio", "Tỷ lệ vòng WOA", "0.3"),
                ("seed", "Seed", "42")]):
            var = self.values[key] = tk.StringVar(value=default)
            ttk.Label(params, text=label).grid(row=row, column=0, sticky="w", pady=5)
            widget = (ttk.Combobox(params, textvariable=var, values=("ox","pmx"), width=7)
                      if key == "cross" else ttk.Entry(params, textvariable=var, width=9))
            widget.grid(row=row, column=1, padx=(8,0), sticky="ew")
            self.fields[key] = widget
        self.run_btn = ttk.Button(side, text="Chạy tối ưu", command=self.start, style="Run.TButton")
        self.run_btn.pack(fill="x", pady=(12, 4))
        self.stop_btn = ttk.Button(side, text="Dừng", command=self.stop)
        self.stop_btn.pack(fill="x")
        self.bar = ttk.Progressbar(side, length=170)
        self.bar.pack(fill="x", pady=(16, 4))
        ttk.Label(side, textvariable=self.status, wraplength=215).pack(anchor="w")

        charts = ttk.Frame(body)
        charts.pack(side="left", fill="both", expand=True)
        self.summary = tk.StringVar()
        ttk.Label(charts, textvariable=self.summary, style="Section.TLabel").pack(anchor="w", pady=(0,6))
        self.figure = Figure(figsize=(6, 5), dpi=100, layout="constrained")
        self.map_ax, self.cost_ax = self.figure.subplots(2, 1, gridspec_kw={"height_ratios":[1.45,1]})
        self.canvas = FigureCanvasTkAgg(self.figure, master=charts)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.demo()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def demo(self):
        xy = np.random.default_rng(42).uniform([0,0], [120,80], (30,2))
        dist = np.linalg.norm(xy[:,None,:] - xy[None,:,:], axis=2)
        self.set_data("Kho mẫu", xy, dist)

    def open_file(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("TSPLIB", "*.tsp")])
        if path:
            try:
                xy, dist = load_tsp(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.status.set(f"Lỗi đọc dữ liệu · {exc}")
                return
            self.set_data(Path(path).stem, xy, dist)

    def set_data(self, name, xy, dist):
        self.xy, self.dist = xy, dist
        self.dataset.set(f"{name}  ·  {len(xy)} trạm")
        self.reset_plots()
        self.bar["value"] = 0
        self.status.set("Sẵn sàng")
        self.update_controls()

    def reset_plots(self):
        self.xs, self.ys = [], []
        ax = self.map_ax
        ax.clear()
        ax.set_title("Lộ trình AGV", loc="left", color=INK, fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
        ax.scatter(*self.xy[1:].T, s=24, color=INK, zorder=3)
        ax.scatter(*self.xy[0], marker="s", s=68, color="#ca671f", zorder=4, label="Trạm xuất phát")
        ax.legend(loc="upper right", fontsize=8)
        self.route_line, = ax.plot([], [], color=TEAL, lw=1.6)
        self.ghost_lines = []
        for _ in range(6):
            line, = ax.plot([], [], color="#4a6fa5", alpha=0.14, lw=0.9, zorder=1)
            self.ghost_lines.append(line)
        ax.margins(.10)
        self.cost_ax.clear()
        self.cost_ax.set_title("Hội tụ", loc="left", color=INK, fontweight="bold")
        self.cost_ax.set(xlabel="Vòng lặp", ylabel="Quãng đường tốt nhất")
        self.curve, = self.cost_ax.plot([], [], color=TEAL, lw=2, drawstyle="steps-post")
        for axes in (ax, self.cost_ax):
            axes.grid(alpha=.16)
            axes.spines[["right","top"]].set_visible(False)
        self.summary.set("Quãng đường  —     ·     Vòng lặp  —")
        self.canvas.draw_idle()

    def update_controls(self):
        algo = self.algorithm.get()
        for w in [self.open_btn, self.demo_btn, self.run_btn, *self.radios]:
            w.configure(state="disabled" if self.busy else "normal")
        self.stop_btn.configure(state="normal" if self.busy and not self.cancel.is_set() else "disabled")
        for key,w in self.fields.items():
            active = (not self.busy and (key != "ratio" or algo=="Hybrid")
                      and (key != "cross" or algo=="GA") and (key not in ("pc","pm") or algo!="WOA"))
            w.configure(state=("readonly" if key=="cross" else "normal") if active else "disabled")

    def start(self):
        if self.busy:
            return
        vals = {k:v.get().strip() for k,v in self.values.items()}
        try:
            solver, cfg = configure(self.algorithm.get(), vals)
        except (ValueError, OverflowError) as exc:
            self.status.set(f"Kiểm tra tham số · {exc}")
            return
        self.busy = True
        self.cancel.clear()
        self.reset_plots()
        self.bar.configure(value=0, maximum=int(vals["iters"]))
        self.update_controls()
        self.status.set("Đang chạy " + self.algorithm.get())
        Thread(target=self.compute, args=(solver, cfg, self.dist), daemon=True).start()
        self.poll_id = self.root.after(20, self.poll)

    def compute(self, solver, cfg, dist):
        # Chỉ luồng giao diện được phép gọi Tk hoặc Matplotlib.
        last_cost = None
        def callback(i, tour, cost,sample_tours=None):
            nonlocal last_cost
            # Nhường luồng định kỳ để TkAgg có thể vẽ khi GA chạy mã Python liên tục.
            if self.cancel.is_set() or (i % 10 == 0 and self.cancel.wait(.002)):
                raise InterruptedError
            route = None
            if cost != last_cost:
                route = np.array(tour, copy=True)
                last_cost = cost
            ghost_copy = None
            if sample_tours:
                ghost_copy = [np.array(t, copy=True) for t in sample_tours[:6]]
            self.queue.put(("step", (i + 1, float(cost), route, ghost_copy)))
        try:
            result = solver(dist, cfg, callback)
            self.queue.put(("done", result))
        except InterruptedError:
            self.queue.put(("stop", None))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def show_route(self, tour):
        closed = np.append(tour, tour[0])
        self.route_line.set_data(*self.xy[closed].T)

    def poll(self):
        self.poll_id = None
        terminal = None
        last_route = None
        last_ghost = None
        steps_before = len(self.xs)
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except Empty:
                break
            if kind != "step":
                terminal = (kind, payload)
                break
            i, cost, route, ghost_copy = payload
            self.xs.append(i)
            self.ys.append(cost)
            if route is not None:
                last_route = route
            if ghost_copy is not None:
              last_ghost = ghost_copy
        if last_route is not None:
            self.show_route(last_route)
        if last_ghost is not None:
          for idx, line in enumerate(self.ghost_lines):
              if idx < len(last_ghost):
                  closed = np.append(last_ghost[idx], last_ghost[idx][0])
                  line.set_data(*self.xy[closed].T)
              else:
                  line.set_data([], [])
        if terminal:
            kind, result = terminal
            if kind == "done":
                self.show_route(result.best_tour)
                self.ys = list(result.history)
                first = 0 if len(self.ys)==int(self.bar["maximum"])+1 else 1
                self.xs = list(range(first, first+len(self.ys)))
                self.status.set(f"Hoàn tất · {result.runtime:.3f} s")
            else:
                self.status.set("Đã dừng" if kind=="stop" else f"Lỗi · {result}")
            self.busy = False
            self.update_controls()
        changed = terminal is not None or len(self.xs) != steps_before
        if changed and self.xs:
            self.curve.set_data(self.xs, self.ys)
            self.cost_ax.relim()
            self.cost_ax.autoscale_view()
            self.bar["value"] = self.xs[-1]
            self.summary.set(f"{self.algorithm.get()}     ·     Quãng đường  {self.ys[-1]:,.2f}     ·     Vòng lặp  {self.xs[-1]}")
        if changed:
            self.canvas.draw_idle()
        if not terminal:
            self.poll_id = self.root.after(75, self.poll)

    def stop(self):
        self.cancel.set()
        self.stop_btn.configure(state="disabled")
        self.status.set("Đang dừng…")

    def close(self):
        self.cancel.set()
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
        self.root.destroy()


def run():
    root = tk.Tk()
    WarehouseForm(root)
    root.mainloop()

from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib import patheffects

from dataclasses import replace
import hybrid_solver
import tsplib_reader


FONT = "Segoe UI"
NAVY = "#102738"
FIELD = "#243f52"
TEAL = "#007969"
INK = "#152e41"
MUTED = "#476175"
PAPER = "#edf2f5"
RED = "#dc5834"
ALGORITHMS = ("GA", "WOA", "Hybrid")
ALGO_LABEL = {name: name for name in ALGORITHMS}
ANIM_SECONDS = 10.0  
REPORT_PRESET = {"pop": "100", "iters": "500", "pc": "0.9", "pm": "0.2",
                 "seed": "0"}
RATIOS = {"GA": 0.0, "WOA": 1.0, "Hybrid": 0.3}
SINGLE_HEADERS = ("Phương án", "Quãng đường", "Xe dự kiến đi", "Pin dùng", "Tính toán", "Vòng", "Seed")
BATCH_HEADERS = ("Thuật toán", "Ngắn nhất", "Sai lệch tốt nhất", "Trung bình", "Sai lệch TB", "Độ lệch chuẩn", "Tính toán/lần")
# TSPLIB reference lengths, used only as denominators for the displayed gaps.
OPTIMA = {"eil51": 426, "berlin52": 7542, "st70": 675}
COLORS = {"GA": TEAL, "WOA": "#b45a10", "Hybrid": "#315dc4"}


def run_report(solver, cfg, dist, cancel, queue):
    """Run the selected configuration sequentially without drawing during timing."""
    runs = []
    for seed in range(30):
        if cancel.is_set():
            raise InterruptedError
        result = solver(dist, replace(cfg, seed=seed))
        if cancel.is_set():
            raise InterruptedError
        runs.append(result)
        queue.put(("progress", seed + 1))
    costs = [r.best_cost for r in runs]
    stats = dict(avg=float(np.mean(costs)), std=float(np.std(costs, ddof=1)),
                 history=np.mean([r.history for r in runs], axis=0),
                 seconds=float(np.mean([r.runtime for r in runs])))
    return runs[int(np.argmin(costs))], stats


def tour_cost(dist, tour):
    """Độ dài chu trình khép kín theo ma trận khoảng cách."""
    t = np.asarray(tour, dtype=int)
    return float(dist[t, np.roll(t, -1)].sum())


def nearest_neighbor_tour(dist, start=0):
    n = len(dist)
    seen = np.zeros(n, dtype=bool)
    tour = [start]
    seen[start] = True
    for _ in range(n - 1):
        row = np.array(dist[tour[-1]], dtype=float)
        row[seen] = np.inf
        k = int(np.argmin(row))
        tour.append(k)
        seen[k] = True
    return np.array(tour, dtype=int)


def rotate_to_start(tour, start=0):
    tour = np.asarray(tour, dtype=int)
    k = int(np.where(tour == start)[0][0])
    return np.roll(tour, -k)


def agv_estimate(distance, scale, speed, drain):
    meters = distance * scale
    return meters, meters / speed, meters / 100.0 * drain


def fmt_time(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} ph"
    if minutes:
        return f"{minutes} ph {secs:02d} s"
    return f"{secs} s"


def _shorter(reference, cost):
    gain = 100.0 * (1.0 - cost / reference) if reference else 0.0
    return f"ngắn hơn {gain:.1f}%" if gain >= 0 else f"dài hơn {-gain:.1f}%"


def build_report(base_file, base_nn, cost, algo, scale, speed, drain):
    def row(name, distance):
        meters, seconds, battery = agv_estimate(distance, scale, speed, drain)
        return f"{name:<22}{meters:>10,.0f} m{fmt_time(seconds):>13}{battery:>9.1f}%"

    lines = [f"{'Phương án':<22}{'Quãng đường':>12}{'Thời gian':>13}{'Pin':>10}",
             row("Thứ tự tệp", base_file), row("Láng giềng gần nhất", base_nn)]
    if cost is None:
        lines.append("Chọn thuật toán rồi bấm Chạy 1 lần hoặc Chạy 30 lần.")
        return "\n".join(lines)
    name = ALGO_LABEL.get(algo, algo)
    lines.append(row(name, cost))
    lines.append(f"{name}: {_shorter(base_file, cost)} so với thứ tự tệp, "
                 f"{_shorter(base_nn, cost)} so với láng giềng gần nhất.")
    if agv_estimate(cost, scale, speed, drain)[2] > 100.0:
        lines.append("Lưu ý: pin dự kiến vượt 100%, robot cần sạc giữa đường.")
    return "\n".join(lines)


def load_tsp(path):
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

    pc, pm = rate("pc", "Xác suất lai"), rate("pm", "Xác suất đột biến")
    if not (0 <= pc <= 1 and 0 <= pm <= 1):
        raise ValueError("Xác suất lai và đột biến phải nằm trong [0, 1].")
    return hybrid_solver.solve, hybrid_solver.HybridConfig(
        pop_size=size, max_iter=rounds, seed=seed, woa_ratio=RATIOS[algo],
        b=1.0, tournament_size=3, elite_size=2,
        crossover_rate=pc, mutation_rate=pm)


class WarehouseForm:
    def __init__(self, root):
        self.root = root
        root.title("Điều phối AGV")
        root.geometry(f"{min(1380,root.winfo_screenwidth()-36)}x{min(840,root.winfo_screenheight()-104)}")
        root.minsize(1060, 650)
        root.configure(bg=PAPER)
        self.queue = Queue()
        self.cancel = Event()
        self.busy = False
        self.poll_id = None
        self.values, self.fields = {}, {}
        self.final_tour = None           
        self.last_cost = self.last_algo = None
        self.base_file = self.base_nn = None
        self.anim = self.anim_id = None
        self.algorithm = tk.StringVar(value="GA")
        self.status = tk.StringVar(value="Sẵn sàng")
        self.dataset = tk.StringVar()
        self._style(root)
        side = tk.Frame(root, bg=NAVY, padx=18, pady=16)
        side.pack(side="left", fill="y")
        tk.Label(side, text="Điều phối AGV", font=(FONT,-23,"bold"),
                 bg=NAVY, fg="white").pack(anchor="w")
        def section(title):
            tk.Label(side, text=title, bg=NAVY, fg="#99d8ce",
                     font=(FONT,-14,"bold")).pack(anchor="w", pady=(10,5))

        section("Dữ liệu kho")
        source = tk.Frame(side, bg=NAVY)
        source.pack(fill="x")
        self.source_name = tk.StringVar()
        self.source_menu = ttk.Combobox(source, width=11, state="readonly",
            textvariable=self.source_name, values=("Kho mẫu", "eil51", "berlin52", "st70"))
        self.source_menu.pack(side="left", fill="x", expand=True, padx=(0,6))
        self.source_menu.bind("<<ComboboxSelected>>", self.select_dataset)
        self.open_btn = ttk.Button(source, text="Mở tệp .tsp", command=self.open_file)
        self.open_btn.pack(side="left")
        section("Thuật toán")
        group = tk.Frame(side, bg=NAVY)
        group.pack(fill="x")
        self.radios = []
        for idx, name in enumerate(ALGORITHMS):
            btn = ttk.Radiobutton(group, text=name, value=name, variable=self.algorithm,
                                  command=self.update_controls, style="Choice.TRadiobutton")
            group.columnconfigure(idx, weight=1, uniform="choices")
            btn.grid(row=0, column=idx, sticky="ew", padx=(0, 3))
            self.radios.append(btn)
        section("Tham số")
        params = tk.Frame(side, bg=NAVY)
        params.pack(fill="x")
        params.columnconfigure(0, weight=1)
        labels = ("Quần thể", "Số vòng", "Xác suất lai", "Xác suất đột biến", "Seed (1 lần)")
        for row, ((key, default), label) in enumerate(zip(REPORT_PRESET.items(), labels)):
            var = self.values[key] = tk.StringVar(value=default)
            tk.Label(params, text=label, bg=NAVY, fg="#e0ebf2",
                     font=(FONT,-13)).grid(row=row, column=0, sticky="w", pady=5)
            widget = ttk.Entry(params, textvariable=var, width=8, justify="right", style="Dark.TEntry")
            widget.grid(row=row, column=1, padx=(12,0), sticky="ew")
            self.fields[key] = widget
        self.preset_btn = ttk.Button(params, text="Đặt lại theo Bảng 3.4", command=self.preset)
        self.preset_btn.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(7, 14))
        self.run_btn = ttk.Button(side, text="Chạy 1 lần", command=self.start, style="Single.TButton")
        self.run_btn.pack(fill="x", pady=(0,6))
        self.batch_btn = ttk.Button(side, text="Chạy 30 lần", command=lambda: self.start(batch=True),
                                    style="Run.TButton")
        self.batch_btn.pack(fill="x", pady=(0,6))
        self.stop_btn = ttk.Button(side, text="Dừng", command=self.stop)
        self.stop_btn.pack(fill="x")
        self.bar = ttk.Progressbar(side, length=170, style="Side.Horizontal.TProgressbar")
        self.bar.pack(fill="x", pady=(9,5))
        tk.Label(side, textvariable=self.status, bg=NAVY, fg="#d5e5e9", font=(FONT,-13),
                 justify="left", wraplength=208).pack(anchor="w")

        charts = tk.Frame(root, bg=PAPER, padx=16, pady=12)
        charts.pack(side="left", fill="both", expand=True)
        top = tk.Frame(charts, bg=PAPER)
        top.pack(fill="x", pady=(0,10))
        tk.Label(top, textvariable=self.dataset, bg=PAPER, fg=INK,
                 font=(FONT,-17,"bold")).pack(side="left")
        self.summary = tk.StringVar()
        tk.Label(top, textvariable=self.summary, bg=PAPER, fg=TEAL,
                 font=(FONT,-14,"bold")).pack(side="right")

        strip = tk.Frame(charts, bg="white", padx=12, pady=8)
        strip.pack(side="bottom", fill="x", pady=(10,0))
        self.report = tk.StringVar()
        self.single_results, self.batch_results = {}, {}
        self.results = self.single_results
        self.batch = False
        self.comparison_title = tk.StringVar()
        table_top = tk.Frame(strip, bg="white")
        table_top.pack(fill="x")
        tk.Label(table_top, textvariable=self.comparison_title, bg="white", fg=INK,
                 font=(FONT,-18,"bold")).pack(side="left")
        self.key_label = tk.Label(table_top, bg="#ccf5e6", fg="#075c4f",
                                  font=(FONT,-14,"bold"), padx=8)
        self.key_label.pack(side="right")
        self.comparison = tk.Frame(strip, bg="white")
        self.comparison.pack(fill="x", pady=(7,5))
        self.cells = []
        for row in range(3 + len(ALGORITHMS)):
            cells = []
            for col, title in enumerate(SINGLE_HEADERS):
                cell = tk.Label(self.comparison, text=title if row == 0 else "",
                                anchor="e" if col else "w", padx=6, pady=4,
                                bg=NAVY, fg="white", font=(FONT,-15,"bold"))
                cell.grid(row=row, column=col, sticky="ew")
                cells.append(cell)
            self.cells.append(cells)
        for col in range(len(SINGLE_HEADERS)):
            self.comparison.columnconfigure(col, weight=1)
        self.note = tk.StringVar()
        note_label = tk.Label(strip, textvariable=self.note, anchor="w", bg="white", fg=MUTED,
                              justify="left", font=(FONT,-13))
        note_label.pack(fill="x")
        strip.bind("<Configure>", lambda e: note_label.configure(wraplength=max(300,e.width-30)))

        panel = tk.Frame(charts, bg="white")
        panel.pack(fill="both", expand=True)
        controls = tk.Frame(panel, bg="white", padx=12, pady=6)
        controls.pack(side="bottom", fill="x")
        self.robot_status = tk.StringVar()
        tk.Label(controls, textvariable=self.robot_status, font=(FONT,-13), bg="white",
                 fg=INK).pack(side="left")
        self.battery = ttk.Progressbar(controls, maximum=100, value=100, length=106)
        self.battery.pack(side="left", padx=9)
        self.play_btn = ttk.Button(controls, text="Phát lại", style="Replay.TButton", command=self.play)
        self.play_btn.pack(side="right")
        agv = tk.Frame(panel, bg="#f5f8fa", padx=12, pady=5)
        agv.pack(side="bottom", fill="x")
        tk.Label(agv, text="Thông số xe", bg="#f5f8fa", fg=INK, font=(FONT,-13,"bold")).pack(side="left")
        for key, label, default in (("scale", "Tỷ lệ (m/đv)", "1.0"),
                                    ("speed", "Tốc độ (m/s)", "1.5"),
                                    ("drain", "Pin (%/100 m)", "1.0")):
            var = self.values[key] = tk.StringVar(value=default)
            tk.Label(agv, text=label, font=(FONT,-13), bg="#f5f8fa", fg=MUTED).pack(side="left", padx=(15,5))
            entry = ttk.Entry(agv, textvariable=var, width=5, justify="center")
            entry.pack(side="left")
            entry.bind("<Return>", lambda _e: self.refresh_report())
            entry.bind("<FocusOut>", lambda _e: self.refresh_report())
            self.fields[key] = entry

        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.figure.get_layout_engine().set(w_pad=.18, h_pad=.14, wspace=.025)
        self.map_ax, self.cost_ax = self.figure.subplots(1, 2, gridspec_kw={"width_ratios":[1.05,1]})
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.source_name.set("eil51")
        self.select_dataset()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _style(self, root):
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT,-13), foreground=INK)
        style.configure("TEntry", padding=4, fieldbackground="white", bordercolor="#c7d5db",
                        lightcolor="white", darkcolor="white")
        style.configure("Dark.TEntry", fieldbackground=FIELD, foreground="white", bordercolor="#3c5569",
                        lightcolor=FIELD, darkcolor=FIELD, insertcolor="white")
        style.map("Dark.TEntry", fieldbackground=[("disabled", NAVY)], foreground=[("disabled", "#869daa")],
                  bordercolor=[("focus","#73dfc6")])
        style.configure("TCombobox", padding=4, bordercolor=FIELD, arrowcolor=INK, background="white")
        style.map("TCombobox", fieldbackground=[("readonly","white")], selectbackground=[("readonly","white")],
                  selectforeground=[("readonly",INK)], foreground=[("readonly",INK)])
        style.configure("TButton", width=0, padding=(9,6), background=FIELD, foreground="#edf6fa",
                        borderwidth=0, focuscolor="#7fd6c6")
        style.map("TButton", background=[("disabled", "#23394a"),("pressed","#406578"),("active","#355565")],
                  foreground=[("disabled","#8ba2b0")])
        for name, bg, fg, hover in (("Run", "#6ee1c2", NAVY, "#95ecd7"),
                                    ("Single","#e0f3f0",NAVY,"#ffffff"),
                                    ("Replay","#e1f3ef",TEAL,"#cff1e5")):
            key = name+".TButton"
            style.configure(key, background=bg, foreground=fg, font=(FONT,-13,"bold"),
                            padding=(12,6 if name=="Replay" else 9))
            style.map(key, background=[("disabled","#e8eef1" if name=="Replay" else FIELD),
                                       ("pressed","#a3c7bf"),("active",hover)],
                      foreground=[("disabled","#788e99")])
        key = "Choice.TRadiobutton"
        style.layout(key, [("Radiobutton.focus", {"sticky":"nswe","children":[
            ("Radiobutton.padding",{"sticky":"nswe","children":[("Radiobutton.label",{"sticky":""})]})]})])
        style.configure(key, padding=(4,8), anchor="center", width=7, background=FIELD,
                        font=(FONT,-13,"bold"), foreground="#dfebef", focuscolor="#519d99")
        style.map(key, background=[("selected","#6ee1c2"),("active","#3e5a70")],
                  foreground=[("selected",NAVY),("disabled","#8ba2b0")])
        style.configure("Horizontal.TProgressbar", background=TEAL, thickness=5,
                        troughcolor="#e2ecee", borderwidth=0, lightcolor=TEAL, darkcolor=TEAL)
        style.configure("Side.Horizontal.TProgressbar", background="#6ee1c2",
                        lightcolor="#6ee1c2", darkcolor="#6ee1c2", troughcolor=FIELD)

    def demo(self):
        xy = np.random.default_rng().uniform([0,0], [120,80], (30,2))
        dist = np.linalg.norm(xy[:,None,:] - xy[None,:,:], axis=2)
        self.set_data("Kho mẫu", xy, dist)

    def select_dataset(self, event=None):
        name = self.source_name.get()
        if name == "Kho mẫu":
            self.demo()
        elif name in ("eil51", "berlin52", "st70"):
            self.load_path(str(Path(__file__).resolve().parent / "data" / (name + ".tsp")))

    def open_file(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("TSPLIB", "*.tsp")])
        self.load_path(path)

    def load_path(self, path):
        if path:
            try:
                xy, dist = load_tsp(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                if not hasattr(self, "loaded_name"):
                    self.demo()
                self.source_name.set(self.loaded_name)
                self.status.set(f"Lỗi đọc dữ liệu · {exc}")
                return
            source = Path(path).resolve()
            optimum = OPTIMA.get(source.stem) if source.parent == Path(__file__).resolve().parent / "data" else None
            self.set_data(source.stem, xy, dist, optimum)

    def set_data(self, name, xy, dist, optimum=None):
        self.optimum = optimum
        self.batch = False
        self.results = self.single_results
        self.loaded_name = name
        self.source_name.set(name)
        self.single_results.clear()
        self.batch_results.clear()
        self.xy, self.dist = xy, dist
        reference = f"  ·  Tối ưu {optimum} đv" if optimum else ""
        self.dataset.set(f"{name}  ·  {len(xy)} trạm{reference}")
        self.final_tour = None
        self.last_cost = self.last_algo = None
        self.base_file = tour_cost(dist, np.arange(len(xy)))
        self.base_nn = tour_cost(dist, nearest_neighbor_tour(dist))
        self.reset_plots()
        self.refresh_report()
        self.bar["value"] = 0
        self.status.set("Sẵn sàng")
        self.update_controls()

    def reset_plots(self):
        self.stop_anim()
        self.xs, self.ys = [], []
        ax = self.map_ax
        ax.clear()
        ax.set_title("Lộ trình AGV", loc="left", color=INK, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#f7fafb")
        ax.scatter(*self.xy[1:].T, s=32, color=INK, edgecolors="white", linewidths=.8, zorder=3)
        ax.scatter(*self.xy[0], marker="s", s=82, color="#e28d25", zorder=8, label="Trạm xuất phát")
        for i, (x, y) in enumerate(self.xy):
            ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(3, 3),
                        fontsize=7.5, color=INK, zorder=7)
        ax.legend(loc="lower center", bbox_to_anchor=(.5,-.105), frameon=False, fontsize=8.5)
        self.route_line, = ax.plot([], [], color=TEAL, lw=1.6)
        self.trail_line, = ax.plot([], [], color=RED, lw=2.6, alpha=.9, zorder=6)
        self.robot_dot, = ax.plot([], [], marker="o", ms=11, color=RED, mec="white", mew=1.5,
                                  ls="none", zorder=7)
        self.ghost_lines = []
        for _ in range(6):
            line, = ax.plot([], [], color="#4a6fa5", alpha=0.14, lw=0.9, zorder=1)
            self.ghost_lines.append(line)
        ax.margins(.075)
        self.cost_ax.clear()
        self.cost_ax.set_title("Hội tụ", loc="left", color=INK, fontweight="bold")
        self.cost_ax.set(xlabel="Vòng lặp", ylabel="Quãng đường tốt nhất (đv)")
        self.cost_ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        for label in ax.texts:
            label.set_path_effects([patheffects.withStroke(linewidth=2, foreground="#f7fafb")])
        self.cost_ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
        self.cost_ax.spines[:].set_visible(False)
        self.cost_ax.grid(axis="y", color="#dee6eb", linewidth=.8)
        self.cost_ax.set_axisbelow(True)
        self.cost_ax.margins(x=.02)
        self.pending = self.cost_ax.text(.5,.5,"Chờ kết quả tối ưu", transform=self.cost_ax.transAxes,
                                         ha="center", va="center", color=MUTED, fontsize=10)
        self.cost_ax.xaxis.set_visible(False)
        self.cost_ax.yaxis.set_visible(False)
        self.draw_histories()
        self.summary.set("Đang tính…" if self.busy else "")
        self.robot_status.set("Xe tại trạm xuất phát · Pin 100%")
        self.battery["value"] = 100
        self.canvas.draw_idle()

    def draw_histories(self):
        """Show only comparable completed runs, plus the current single-run trace."""
        ax = self.cost_ax
        for line in list(ax.lines):
            line.remove()
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        title = "Hội tụ trung bình · 30 lần" if self.batch else "Hội tụ · 1 lần"
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        active = self.algorithm.get() if self.busy and not self.batch else None
        self.curve = None
        for name in ALGORITHMS:
            if name not in self.results and name != active:
                continue
            history = self.results[name][2]["history"] if name in self.results else []
            line, = ax.plot(range(1, len(history)+1), history, color=COLORS[name],
                            label=name, lw=1.9, drawstyle="default" if self.batch else "steps-post")
            if name == active:
                self.curve = line
            if name == "Hybrid":
                rounds = int(self.run_settings["iters"]) if name == active else len(history)
                switch = round(rounds * RATIOS[name])
                if 0 < switch < rounds:
                    ax.axvline(switch, color=MUTED, ls="--", lw=1, label=f"Chuyển pha ({switch})")
        visible = bool(self.results)
        self.pending.set_visible(not visible)
        ax.xaxis.set_visible(visible)
        ax.yaxis.set_visible(visible)
        if ax.lines:
            ax.legend(fontsize=8.5, ncol=2, framealpha=.94, edgecolor="#edf2f5")
        ax.relim()
        ax.autoscale_view()

    def update_controls(self):
        algo = self.algorithm.get()
        self.source_menu.configure(state="disabled" if self.busy else "readonly")
        for w in [self.open_btn, self.run_btn, self.batch_btn, self.preset_btn, *self.radios]:
            w.configure(state="disabled" if self.busy else "normal")
        self.stop_btn.configure(state="normal" if self.busy and not self.cancel.is_set() else "disabled")
        self.play_btn.configure(
            state="normal" if (not self.busy and self.final_tour is not None) else "disabled")
        for key, w in self.fields.items():
            active = not self.busy and (algo != "WOA" or key not in ("pc", "pm"))
            w.configure(state="normal" if active else "disabled")

    def preset(self):
        for key, value in REPORT_PRESET.items():
            self.values[key].set(value)
        self.status.set("Đã đặt cấu hình Bảng 3.4: N = 100, Tmax = 500, pc = 0,9, pm = 0,2")

    def start(self, batch=False):
        if self.busy:
            return
        if batch:
            self.preset()
        vals = {k:v.get().strip() for k,v in self.values.items()}
        if not vals["seed"]:
            vals["seed"] = str(int(np.random.default_rng().integers(2**31)))
        try:
            solver, cfg = configure(self.algorithm.get(), vals)
        except (ValueError, OverflowError) as exc:
            self.status.set(f"Kiểm tra tham số · {exc}")
            return
        self.busy = True
        self.batch = batch
        self.results = self.batch_results if batch else self.single_results
        if not batch and any(any(settings[k] != vals[k] for k in REPORT_PRESET if k != "seed")
                             for _, _, settings in self.results.values()):
            self.results.clear()
        self.run_settings = vals
        self.cancel.clear()
        self.final_tour = None
        self.last_cost = self.last_algo = None
        self.reset_plots()
        self.refresh_report()
        self.bar.configure(value=0, maximum=30 if batch else int(vals["iters"]))
        self.update_controls()
        self.status.set("Đang chạy " + self.algorithm.get() + (" · 0/30" if batch else ""))
        Thread(target=self.compute, args=(solver, cfg, self.dist), daemon=True).start()
        self.poll_id = self.root.after(20, self.poll)

    def compute(self, solver, cfg, dist):
        last_cost = None
        def callback(i, tour, cost,sample_tours=None):
            nonlocal last_cost
            if self.cancel.is_set():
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
            if self.batch:
                result = run_report(solver, cfg, dist, self.cancel, self.queue)
            else:
                result = solver(dist, cfg, callback)
            self.queue.put(("done", result))
        except InterruptedError:
            self.queue.put(("stop", None))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def show_route(self, tour):
        closed = np.append(tour, tour[0])
        self.route_line.set_data(*self.xy[closed].T)

    def agv_params(self):
        def number(key, default):
            try:
                value = float(self.values[key].get().replace(",", "."))
            except ValueError:
                return default
            return value if value > 0 else default
        return number("scale", 1.0), number("speed", 1.5), number("drain", 1.0)

    def refresh_report(self):
        if self.base_file is None:
            return
        self.report.set(build_report(self.base_file, self.base_nn, self.last_cost,
                                     self.last_algo, *self.agv_params()))
        lines = self.report.get().splitlines()
        if self.busy and self.last_cost is None:
            self.note.set(f"Đang chạy {self.algorithm.get()}… Bảng giữ kết quả đã hoàn tất.")
        else:
            self.note.set("\n".join(lines[4:] if self.last_cost is not None else lines[3:]))
        self.comparison_title.set("So sánh 30 lần chạy   ·   Seed 0–29" if self.batch else "So sánh từng lần chạy")
        compare = len(self.results) > 1
        self.key_label.configure(text="Ô xanh = tốt nhất từng cột" if compare else "",
                                 bg="#ccf5e6" if compare else "white")
        sort_col = 3 if self.batch else 1
        for col, title in enumerate(BATCH_HEADERS if self.batch else SINGLE_HEADERS):
            self.cells[0][col].configure(text=title + (" ↓" if col == sort_col else ""),
                                         bg=TEAL if col == sort_col else NAVY)
        rows = [("Thứ tự tệp", self.base_file, None, None),
                ("Láng giềng gần nhất", self.base_nn, None, None)]
        if self.batch:
            rows = []
            scale = self.agv_params()[0]
            info = f"1 đơn vị bản đồ (đv) = {scale:g} m"
            if len(self.results) > 1:
                def leaders(index):
                    low = min(row[index] for row in self.results.values())
                    return ", ".join(a for a in ALGORITHMS if a in self.results and self.results[a][index] == low)
                info += f"      ·      Trung bình ngắn nhất: {leaders(0)}      ·      Tính nhanh nhất: {leaders(1)}"
            else:
                info += "      ·      Sai lệch so với quãng đường tối ưu chuẩn." if self.optimum else "      ·      Chưa có mốc tối ưu chuẩn."
            self.note.set(info)
        ordered = sorted(self.results, key=lambda name: self.results[name][0], reverse=True)
        rows.extend((name, *self.results[name]) for name in ordered)
        if compare:
            shortest = min(r[0] for r in self.results.values())
            fastest = min(r[1] for r in self.results.values())
            if self.batch:
                best_route = min(r[2]["best"] for r in self.results.values())
                lowest_std = min(r[2]["std"] for r in self.results.values())
        for i, cells in enumerate(self.cells[1:], 1):
            if i > len(rows):
                for cell in cells:
                    cell.grid_remove()
                continue
            name, cost, runtime, settings = rows[i-1]
            winners = set()
            if compare and settings is not None:
                if cost == shortest:
                    winners.update((3, 4) if self.batch else (1, 2, 3))
                if runtime == fastest:
                    winners.add(6 if self.batch else 4)
                if self.batch and settings["best"] == best_route:
                    winners.update((1, 2))
                if self.batch and settings["std"] == lowest_std:
                    winners.add(5)
            if self.batch:
                def gap(value):
                    return f"{(value / self.optimum - 1):.2%}" if self.optimum else "—"
                values = [name, f"{settings['best']:,.0f} đv", gap(settings["best"]), f"{cost:,.1f} đv",
                          gap(cost), f"{settings['std']:,.1f} đv", f"{runtime:.3f} s"]
            else:
                meters, seconds, battery = agv_estimate(cost, *self.agv_params())
                values = [name, f"{meters:,.2f} m", fmt_time(seconds), f"{battery:.1f}%"]
                values += ([f"{runtime:.3f} s", settings["iters"], settings["seed"]]
                           if settings else ["—"] * 3)
            for col, (cell, value) in enumerate(zip(cells, values)):
                highlight = col in winners and value != "—"
                cell.configure(text=value, bg="#ccf5e6" if highlight else ("white" if i%2 else "#f0f5f8"),
                               fg="#075c4f" if highlight else INK,
                               font=(FONT,-16, "bold" if highlight or col == 0 else "normal"))
                cell.grid()

    def stop_anim(self):
        if self.anim_id is not None:
            self.root.after_cancel(self.anim_id)
        self.anim_id = self.anim = None

    def play(self):
        if self.busy or self.final_tour is None:
            return
        self.stop_anim()
        pts = self.xy[np.append(self.final_tour, self.final_tour[0])]
        seg = np.hypot(*np.diff(pts, axis=0).T)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        battery_used = agv_estimate(self.last_cost, *self.agv_params())[2]
        self.anim = {"pts": pts, "seg": seg, "cum": cum, "t0": perf_counter(),
                     "battery_used": battery_used}
        self.tick()

    def tick(self):
        a = self.anim
        if a is None:
            return
        frac = min(1.0, (perf_counter() - a["t0"]) / ANIM_SECONDS)
        travelled = frac * a["cum"][-1]
        i = int(np.searchsorted(a["cum"], travelled, side="right")) - 1
        i = min(max(i, 0), len(a["seg"]) - 1)
        length = a["seg"][i]
        t = min((travelled - a["cum"][i]) / length, 1.0) if length > 0 else 1.0
        pos = a["pts"][i] + t * (a["pts"][i + 1] - a["pts"][i])
        self.trail_line.set_data(*np.vstack([a["pts"][:i + 1], pos]).T)
        self.robot_dot.set_data([pos[0]], [pos[1]])
        left = 100.0 - frac * a["battery_used"]
        self.battery["value"] = max(left, 0.0)
        if left <= 0:
            note = "hết pin, cần sạc"
        else:
            note = f"pin còn {left:.1f}%"
        if frac >= 1.0:
            self.robot_status.set(f"Robot đã về trạm xuất phát · {note}")
            self.anim_id = self.anim = None
        else:
            self.robot_status.set(f"Robot đã đi {100 * frac:.0f}% lộ trình · {note}")
            self.anim_id = self.root.after(40, self.tick)
        self.canvas.draw_idle()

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
            if kind == "progress":
                self.bar["value"] = payload
                self.status.set(f"{self.algorithm.get()} · {payload}/30 lần")
                continue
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
                if self.batch:
                    result, stats = result
                self.show_route(result.best_tour)
                self.ys = list(result.history)
                first = 0 if len(self.ys)==int(self.bar["maximum"])+1 else 1
                self.xs = list(range(first, first+len(self.ys)))
                self.status.set(f"Hoàn tất · {result.runtime:.3f} s")
                self.final_tour = rotate_to_start(result.best_tour)
                self.last_cost = float(result.best_cost)
                self.last_algo = self.algorithm.get()
                if self.batch:
                    settings = dict(self.run_settings, best=self.last_cost, std=stats["std"],
                                    history=stats["history"])
                    self.results[self.last_algo] = (stats["avg"], stats["seconds"], settings)
                    self.status.set(f"30/30 lần · {stats['seconds']:.3f} s/lần")
                else:
                    settings = dict(self.run_settings, history=tuple(result.history))
                    self.results[self.last_algo] = (self.last_cost, result.runtime, settings)
                self.refresh_report()
                self.root.after(150, self.play)
            else:
                self.status.set("Đã dừng" if kind=="stop" else f"Lỗi · {result}")
            self.busy = False
            if kind != "done":
                self.note.set("Lượt chạy chưa hoàn tất. Bảng giữ kết quả trước đó.")
            self.update_controls()
        changed = terminal is not None or len(self.xs) != steps_before
        if terminal:
            self.draw_histories()
        elif changed and self.xs:
            self.pending.set_visible(False)
            self.cost_ax.xaxis.set_visible(True)
            self.cost_ax.yaxis.set_visible(True)
            self.curve.set_data(self.xs, self.ys)
            self.cost_ax.relim()
            self.cost_ax.autoscale_view()
        if changed and self.xs and (not terminal or terminal[0] == "done"):
            self.bar["value"] = 30 if self.batch else self.xs[-1]
            self.summary.set(f"{self.algorithm.get()}     ·     {'Tốt nhất' if self.batch else 'Quãng đường'}  {self.ys[-1]:,.2f} đv   ·   Vòng  {self.xs[-1]}")
        if changed:
            self.canvas.draw_idle()
        if not terminal:
            self.poll_id = self.root.after(75, self.poll)

    def stop(self):
        self.cancel.set()
        self.stop_btn.configure(state="disabled")
        self.status.set("Dừng sau lượt hiện tại…" if self.batch else "Đang dừng…")

    def close(self):
        self.cancel.set()
        self.stop_anim()
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
        self.root.destroy()


def run():
    root = tk.Tk()
    WarehouseForm(root)
    root.mainloop()

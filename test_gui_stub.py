import sys, time, types
import matplotlib
matplotlib.use("Agg")
import numpy as np

class W:
    def __init__(self, *a, **k): self.opts = dict(k)
    def pack(self, *a, **k): return self
    grid = place = pack
    def configure(self, *a, **k): self.opts.update(k)
    config = configure
    def bind(self, *a, **k): pass
    def __setitem__(self, k, v): self.opts[k] = v
    def __getitem__(self, k): return self.opts.get(k, 0)
    def get_tk_widget(self): return self
class StringVar:
    def __init__(self, value=""): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v
class Tk(W):
    def __init__(self): super().__init__(); self.cbs = {}; self.n = 0; self.destroyed = False
    def title(self, *a): pass
    def geometry(self, *a): pass
    def minsize(self, *a): pass
    def protocol(self, *a): pass
    def after(self, ms, fn=None): self.n += 1; self.cbs[self.n] = fn; return self.n
    def after_cancel(self, i): self.cbs.pop(i, None)
    def destroy(self): self.destroyed = True
class Style(W):
    def theme_use(self, *a): pass
    def map(self, *a, **k): pass
tk = types.ModuleType("tkinter"); ttk = types.ModuleType("tkinter.ttk"); fd = types.ModuleType("tkinter.filedialog")
for n in ("Frame", "Label"): setattr(tk, n, W)
tk.StringVar, tk.Tk = StringVar, Tk
for n in ("Frame", "Label", "Button", "Radiobutton", "Combobox", "Entry", "Progressbar"): setattr(ttk, n, W)
ttk.Style = Style
fd.askopenfilename = lambda **k: ""
tk.ttk, tk.filedialog = ttk, fd
sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk, "tkinter.filedialog": fd})
be = types.ModuleType("matplotlib.backends.backend_tkagg")
class FigureCanvasTkAgg(W):
    def __init__(self, fig, master=None): super().__init__(); self.fig = fig; self.draws = 0
    def draw_idle(self): self.draws += 1
be.FigureCanvasTkAgg = FigureCanvasTkAgg
sys.modules["matplotlib.backends.backend_tkagg"] = be

sys.path[:0] = ["/home/claude/demo", "/home/claude/ch3"]
import gui

fails = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info)
    if not cond: fails.append(name)

def run_until_done(form, limit=60):
    t0 = time.time()
    while form.busy and time.time() - t0 < limit:
        form.poll(); time.sleep(0.02)
    form.poll()
    return not form.busy

root = gui.tk.Tk(); form = gui.WarehouseForm(root)

rep = form.report.get()
check("báo cáo ban đầu có thứ tự tệp và láng giềng gần nhất", "Thứ tự tệp" in rep and "Láng giềng gần nhất" in rep and "Chưa chạy" in rep)
n_labels = len([c for c in form.map_ax.texts])
check("30 nhãn số trên bản đồ", n_labels == 30, str(n_labels))
check("nút Phát lại bị khóa khi chưa có lộ trình", form.play_btn.opts.get("state") == "disabled")
nn = gui.nearest_neighbor_tour(form.dist)
check("NN là hoán vị hợp lệ bắt đầu từ 0", sorted(nn.tolist()) == list(range(30)) and nn[0] == 0)

form.algorithm.set("GA"); form.preset()
check("preset đặt 100/500/0.2", (form.values["pop"].get(), form.values["iters"].get(), form.values["pm"].get()) == ("100", "500", "0.2"))
form.start(); ok = run_until_done(form)
check("GA chạy xong", ok, form.status.get())
ft = form.final_tour
check("lộ trình bắt đầu từ trạm 0 và đủ 30 trạm", ft[0] == 0 and sorted(ft.tolist()) == list(range(30)))
check("chi phí khớp ma trận", abs(gui.tour_cost(form.dist, ft) - form.last_cost) < 1e-6, f"{form.last_cost:.2f}")
check("GA ngắn hơn láng giềng gần nhất và thứ tự tệp", form.last_cost < form.base_nn < form.base_file, f"{form.last_cost:.1f} < {form.base_nn:.1f} < {form.base_file:.1f}")
check("báo cáo có dòng so sánh GA", "GA:" in form.report.get() and "ngắn hơn" in form.report.get())
check("nút Phát lại mở khi có lộ trình", form.play_btn.opts.get("state") == "normal")
check("tự lên lịch phát robot sau khi xong", any(True for _ in form.root.cbs.values()))

clock = {"t": 1000.0}; gui.perf_counter = lambda: clock["t"]
form.play(); a = form.anim
pts, cum = a["pts"], a["cum"]
check("điểm đầu và cuối của đường robot là trạm 0", np.allclose(pts[0], form.xy[0]) and np.allclose(pts[-1], form.xy[0]))
for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    clock["t"] = 1000.0 + frac * gui.ANIM_SECONDS; form.tick()
    x, y = form.robot_dot.get_data(); pos = np.array([x[0], y[0]])
    want_d = frac * cum[-1]
    tx, ty = form.trail_line.get_data(); trail = np.column_stack([tx, ty])
    trail_len = np.hypot(*np.diff(trail, axis=0).T).sum() if len(trail) > 1 else 0.0
    check(f"frac={frac}: độ dài vệt robot = quãng đã đi", abs(trail_len - want_d) < 1e-6, f"{trail_len:.2f}/{want_d:.2f}")
    if frac == 0.5: form.figure.savefig("/home/claude/demo_test/frame_50.png", dpi=110)
check("cuối hành trình robot về trạm 0", np.allclose(pos, form.xy[0]))
need = gui.agv_estimate(form.last_cost, *form.agv_params())[2]
check("thanh pin = 100 − pin dự kiến", abs(form.battery.opts["value"] - (100 - need)) < 1e-6, f"{form.battery.opts['value']:.2f}")
check("lịch phát robot kết thúc", form.anim is None and form.anim_id is None)
form.figure.savefig("/home/claude/demo_test/frame_100.png", dpi=110)

xy, dist = gui.load_tsp("/home/claude/ch3/data/berlin52.tsp"); form.set_data("berlin52", xy, dist)
check("set_data xóa lộ trình cũ", form.final_tour is None)
for algo in ("Hybrid", "WOA"):
    form.algorithm.set(algo); form.start(); ok = run_until_done(form)
    ft = form.final_tour
    check(f"{algo} berlin52 xong, bắt đầu từ trạm 0", ok and ft[0] == 0 and sorted(ft.tolist()) == list(range(52)), f"cost={form.last_cost:.0f}")
    check(f"{algo}: chi phí khớp ma trận", abs(gui.tour_cost(form.dist, ft) - form.last_cost) < 1e-6)
    check(f"{algo}: nhãn trong báo cáo", gui.ALGO_LABEL[algo] in form.report.get())
check("WOA (bản cắt biên) dài hơn thứ tự tệp hoặc nêu 'dài hơn' nếu kém", ("ngắn hơn" in form.report.get()) or ("dài hơn" in form.report.get()))
form.figure.savefig("/home/claude/demo_test/berlin52_done.png", dpi=110)

form.algorithm.set("GA"); form.values["iters"].set("5000"); form.values["pop"].set("200")
form.start(); time.sleep(0.2); form.stop(); ok = run_until_done(form)
check("Dừng hoạt động", ok and form.status.get() == "Đã dừng" and form.final_tour is None, form.status.get())

form.values["scale"].set("abc"); form.values["speed"].set("-3"); form.values["drain"].set("0")
check("thông số sai quay về mặc định", form.agv_params() == (1.0, 1.5, 1.0))
txt = gui.build_report(1000.0, 800.0, 900.0, "GA", 1.0, 1.5, 20.0)
check("pin vượt 100% có cảnh báo sạc", "cần sạc giữa đường" in txt)
txt2 = gui.build_report(1000.0, 800.0, 900.0, "GA", 1.0, 1.5, 1.0)
check("kém hơn NN thì ghi 'dài hơn'", "dài hơn 12.5% so với láng giềng gần nhất" in txt2, txt2.splitlines()[-1])
check("fmt_time", (gui.fmt_time(59), gui.fmt_time(125), gui.fmt_time(3900)) == ("59 s", "2 ph 05 s", "1 h 05 ph"))
form.close(); check("đóng cửa sổ", root.destroyed)
print("\nTHẤT BẠI:" if fails else "\nTẤT CẢ ĐẠT", fails if fails else "")

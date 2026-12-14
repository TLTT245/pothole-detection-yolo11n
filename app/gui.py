"""Cửa sổ chọn nguồn cho ứng dụng phát hiện ổ gà (Tkinter, có sẵn trong Python).

    python -m app.gui        (hoặc nháy đúp run_app.bat)
"""
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import phone_config
from .main import DEFAULT_WEIGHTS, ROOT

MODES = [("Ảnh / thư mục ảnh", "image"), ("Video", "video"), ("Webcam", "webcam"), ("Camera điện thoại (VDO.Ninja)", "phone")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Phát hiện ổ gà – YOLO11n (Huế)")
        self.resizable(False, False)
        pad = dict(padx=8, pady=4)
        self.mode = tk.StringVar(value="image")
        self.target = tk.StringVar()
        self.webcam = tk.StringVar(value="0")
        self.stream = tk.StringVar(value="CAM_HUE_01")
        self.password = tk.StringVar(value=phone_config.VDO_PASSWORD)
        self.weights = tk.StringVar(value=str(DEFAULT_WEIGHTS))
        self.conf = tk.DoubleVar(value=0.3)
        self.save = tk.BooleanVar(value=True)
        self.video_start = tk.StringVar()
        self.openvino = tk.BooleanVar(value=False)

        f = ttk.LabelFrame(self, text="1. Nguồn"); f.grid(row=0, column=0, sticky="ew", **pad)
        for i, (lbl, val) in enumerate(MODES):
            ttk.Radiobutton(f, text=lbl, value=val, variable=self.mode, command=self._refresh).grid(row=i, column=0, sticky="w", padx=6)

        self.box = ttk.LabelFrame(self, text="2. Chọn"); self.box.grid(row=1, column=0, sticky="ew", **pad)

        g = ttk.LabelFrame(self, text="3. Mô hình"); g.grid(row=2, column=0, sticky="ew", **pad)
        ttk.Entry(g, textvariable=self.weights, width=52).grid(row=0, column=0, padx=6, pady=2)
        ttk.Button(g, text="...", width=3, command=self._pick_weights).grid(row=0, column=1)
        ttk.Label(g, text="Ngưỡng confidence (video/điện thoại: 0,3; ảnh: 0,5)").grid(row=1, column=0, sticky="w", padx=6)
        self.conf_lbl = ttk.Label(g, text="0.30"); self.conf_lbl.grid(row=1, column=1)
        ttk.Scale(g, from_=0.1, to=0.9, variable=self.conf, length=330,
                  command=lambda v: self.conf_lbl.config(text=f"{float(v):.2f}")).grid(row=2, column=0, columnspan=2, padx=6)
        ttk.Checkbutton(g, text="Lưu kết quả + ghi từng ổ gà theo ID (cần để tạo bản đồ)", variable=self.save).grid(row=3, column=0, columnspan=2, sticky="w", padx=6)
        ttk.Checkbutton(g, text="Tăng tốc OpenVINO (CPU Intel, cần pip install openvino)", variable=self.openvino).grid(row=4, column=0, columnspan=2, sticky="w", padx=6)
        self.gate = tk.BooleanVar(value=True)
        ttk.Checkbutton(g, text="Lọc khung nhòe/rung + chỉ xét vùng mặt đường (giảm báo nhầm khi rung)",
                        variable=self.gate).grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
        self.sensitive = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="Chế độ nhạy: xác nhận ổ gà sau 3 lần thấy (bắt thêm, nhưng nhiều báo nhầm hơn –\n"
                                "nên xem lại ảnh từng ổ gà trên bản đồ)", variable=self.sensitive).grid(
            row=6, column=0, columnspan=2, sticky="w", padx=6)

        ttk.Button(self, text="▶  Bắt đầu", command=self._start).grid(row=3, column=0, sticky="ew", **pad)
        ttk.Label(self, text="Trong cửa sổ video: Q thoát · SPACE tạm dừng · S chụp · +/- đổi ngưỡng",
                  foreground="#52606d").grid(row=4, column=0, **pad)

        # ---- 4. bản đồ sau chuyến đi ----
        self.session = tk.StringVar(value=self._latest_session())
        self.gpx = tk.StringVar()
        self.offset = tk.StringVar(value="0")
        mp = ttk.LabelFrame(self, text="4. Tạo bản đồ sau chuyến đi (ghép GPS từ file .gpx của iPhone)")
        mp.grid(row=5, column=0, sticky="ew", **pad)
        ttk.Label(mp, text="Phiên đã lưu").grid(row=0, column=0, sticky="w", padx=6)
        ttk.Entry(mp, textvariable=self.session, width=40).grid(row=0, column=1, pady=2)
        ttk.Button(mp, text="...", width=3, command=lambda: self._pick_into(self.session, folder=True)).grid(row=0, column=2)
        ttk.Label(mp, text="File GPS (.gpx)").grid(row=1, column=0, sticky="w", padx=6)
        ttk.Entry(mp, textvariable=self.gpx, width=40).grid(row=1, column=1, pady=2)
        ttk.Button(mp, text="...", width=3, command=lambda: self._pick_into(self.gpx, types=[("GPX", "*.gpx")])).grid(row=1, column=2)
        ttk.Label(mp, text="Lệch giờ (giây)").grid(row=2, column=0, sticky="w", padx=6)
        ttk.Spinbox(mp, from_=-120, to=120, increment=0.5, textvariable=self.offset, width=8).grid(row=2, column=1, sticky="w")
        ttk.Button(mp, text="🗺  Tạo bản đồ", command=self._make_map).grid(row=3, column=0, columnspan=3, sticky="ew", padx=6, pady=4)
        self._refresh()

    def _latest_session(self):
        d = ROOT / "outputs"
        cands = sorted((p for p in d.glob("*") if (p / "potholes_raw.csv").exists()), key=lambda p: p.stat().st_mtime) if d.exists() else []
        return str(cands[-1]) if cands else ""

    def _pick_into(self, var, folder=False, types=None):
        p = filedialog.askdirectory(initialdir=str(ROOT / "outputs")) if folder else \
            filedialog.askopenfilename(filetypes=(types or []) + [("Tất cả", "*.*")])
        if p:
            var.set(p)

    def _make_map(self):
        from . import make_map
        s, g = self.session.get().strip(), self.gpx.get().strip()
        if not (Path(s) / "potholes_raw.csv").exists():
            self.session.set(self._latest_session())
            messagebox.showerror("Thiếu phiên", "Chọn thư mục phiên trong outputs/ (có potholes_raw.csv).\n"
                                 "Phiên chỉ được tạo khi bật 'Lưu kết quả'."); return
        if not Path(g).exists():
            messagebox.showerror("Thiếu GPX", "Chọn file .gpx xuất từ app GPS trên iPhone."); return
        try:
            path, rep = make_map.build(s, g, float(self.offset.get() or 0))
        except Exception as e:
            messagebox.showerror("Lỗi tạo bản đồ", str(e)); return
        msg = (f"Ổ gà đã ghi: {rep['potholes_recorded']}\nCó tọa độ: {rep['located']}\n"
               f"Điểm trên bản đồ (sau khi gộp < {rep['merge_radius_m']:.0f} m): {rep['on_map_after_merge']}\n"
               f"Giờ GPS: {rep['gpx_range_local']}\nGiờ ổ gà: {rep['potholes_range_local']}")
        if rep["outside_gpx"]:
            msg += (f"\n\n⚠ {rep['outside_gpx']} ổ gà nằm ngoài thời gian của file GPX: kiểm tra lại file GPX "
                    "hoặc đồng hồ máy tính (chỉnh 'Lệch giờ').")
        messagebox.showinfo("Đã tạo bản đồ", msg)
        import webbrowser
        webbrowser.open(Path(path).resolve().as_uri())

    def _refresh(self):
        for w in self.box.winfo_children():
            w.destroy()
        m = self.mode.get()
        if m in ("image", "video"):
            ttk.Entry(self.box, textvariable=self.target, width=52).grid(row=0, column=0, padx=6, pady=4)
            ttk.Button(self.box, text="Chọn file", command=self._pick_file).grid(row=0, column=1, padx=2)
            if m == "image":
                ttk.Button(self.box, text="Chọn thư mục", command=self._pick_dir).grid(row=0, column=2, padx=2)
            else:
                ttk.Label(self.box, text="Giờ bắt đầu quay (tự đọc từ video iPhone;\nbỏ trống nếu không cần GPS)",
                          foreground="#52606d").grid(row=1, column=0, sticky="w", padx=6)
                ttk.Entry(self.box, textvariable=self.video_start, width=20).grid(row=1, column=1, columnspan=2, sticky="w")
        elif m == "webcam":
            ttk.Label(self.box, text="Số thứ tự webcam (0 = webcam laptop)").grid(row=0, column=0, sticky="w", padx=6)
            ttk.Spinbox(self.box, from_=0, to=5, textvariable=self.webcam, width=5).grid(row=0, column=1)
        else:
            ttk.Label(self.box, text="Stream ID").grid(row=0, column=0, sticky="w", padx=6)
            ttk.Entry(self.box, textvariable=self.stream, width=20).grid(row=0, column=1, sticky="w")
            ttk.Label(self.box, text="Mật khẩu").grid(row=1, column=0, sticky="w", padx=6)
            ttk.Entry(self.box, textvariable=self.password, width=20).grid(row=1, column=1, sticky="w")
            ttk.Button(self.box, text="Chép link cho điện thoại", command=self._copy_link).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=4)

    def _pick_file(self):
        types = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp")] if self.mode.get() == "image" else [("Video", "*.mp4 *.avi *.mov *.mkv")]
        p = filedialog.askopenfilename(filetypes=types + [("Tất cả", "*.*")])
        if p:
            self.target.set(p)
            if self.mode.get() == "video":     # video iPhone: tự đọc giờ bắt đầu quay để ghép GPS
                from datetime import datetime
                from .video_meta import creation_time
                try:
                    t, _ = creation_time(p)
                except Exception:
                    t = None
                self.video_start.set(datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S") if t else "")

    def _pick_dir(self):
        p = filedialog.askdirectory()
        if p:
            self.target.set(p)

    def _pick_weights(self):
        p = filedialog.askopenfilename(initialdir=str(ROOT / "models"), filetypes=[("YOLO", "*.pt"), ("Tất cả", "*.*")])
        if p:
            self.weights.set(p)

    def _copy_link(self):
        link = phone_config.phone_link(self.stream.get().strip(), self.password.get().strip())
        self.clipboard_clear(); self.clipboard_append(link)
        messagebox.showinfo("Link điện thoại", f"Đã chép. Mở link này trên điện thoại (Chrome/Safari), cho phép camera:\n\n{link}")

    def _start(self):
        m = self.mode.get()
        target = {"image": self.target.get(), "video": self.target.get(), "webcam": self.webcam.get(), "phone": self.stream.get()}[m].strip()
        if not target or (m in ("image", "video") and not Path(target).exists()):
            messagebox.showerror("Thiếu nguồn", "Hãy chọn file/thư mục hợp lệ."); return
        if not Path(self.weights.get()).exists():
            messagebox.showerror("Thiếu mô hình", f"Không thấy {self.weights.get()}"); return
        cmd = [sys.executable, "-m", "app.main", m, target, "--weights", self.weights.get(), "--conf", f"{self.conf.get():.2f}"]
        if self.save.get(): cmd.append("--save")
        if self.openvino.get(): cmd.append("--openvino")
        if not self.gate.get(): cmd += ["--no-gate", "--roi-top", "0"]
        if self.sensitive.get(): cmd += ["--min-hits", "3", "--min-duration", "0.1"]
        if m == "phone": cmd += ["--password", self.password.get().strip()]
        vs = self.video_start.get().strip()
        if m == "video" and vs:
            from datetime import datetime
            try:
                datetime.fromisoformat(vs)
            except ValueError:
                messagebox.showerror("Giờ bắt đầu sai", "Nhập dạng 2026-11-14 16:05:30"); return
            cmd += ["--video-start", vs]
        subprocess.Popen(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    App().mainloop()

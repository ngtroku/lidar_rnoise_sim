"""Graphical user interface (PySide6 + pyqtgraph). UI text is English only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import config
from ..connectors import exporter, loader
from ..session import Session

try:                                         # the 3D viewer needs PyOpenGL
    import pyqtgraph.opengl as gl
except Exception:                            # noqa: BLE001
    gl = None

N_BINS = 24                                  # colour steps for intensity / height
AXES = {"x-y": (0, 1), "x-z": (0, 2), "y-z": (1, 2)}


def colour_bins(xyz, intensity, label):
    """Colour index per point: 0..N_BINS-1 by intensity (or height), N_BINS for simulated points."""
    if len(xyz) == 0:
        return np.zeros(0, np.int64)
    if intensity is not None:
        v = intensity.astype(np.float64) / 255.0
    else:
        z = xyz[:, 2]
        lo, hi = np.percentile(z, [1, 99])
        v = (z - lo) / (hi - lo) if hi > lo else np.zeros(len(z))
    b = np.clip((v * N_BINS).astype(np.int64), 0, N_BINS - 1)
    if label is not None:
        b[label == 2] = N_BINS
    return b


class PointView(QtWidgets.QWidget):
    """One point-cloud view with a 2D bird's-eye page and a 3D page."""

    def __init__(self, title, view_settings):
        super().__init__()
        self.settings = view_settings
        self.xyz = np.zeros((0, 3))
        self.bins = np.zeros(0, np.int64)
        self.palette = self._palette()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QtWidgets.QLabel(title))
        self.stack = QtWidgets.QStackedWidget()
        lay.addWidget(self.stack, 1)

        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.setMenuEnabled(False)
        self.items = []
        for _ in range(N_BINS + 1):
            it = pg.ScatterPlotItem(pen=None, pxMode=True)
            self.plot.addItem(it)
            self.items.append(it)
        self.stack.addWidget(self.plot)

        self.gl_view, self.gl_item = None, None
        if gl is not None:
            self.gl_view = gl.GLViewWidget()
            self.gl_view.setCameraPosition(distance=60)
            self.gl_item = gl.GLScatterPlotItem(pos=np.zeros((1, 3), np.float32), size=2, pxMode=True)
            self.gl_item.setGLOptions("opaque")
            self.gl_view.addItem(self.gl_item)
            self.stack.addWidget(self.gl_view)
        self.apply_settings()

    def _palette(self):
        lut = pg.colormap.get("viridis").getLookupTable(nPts=N_BINS, alpha=False)
        return np.vstack([np.asarray(lut, np.uint8)[:, :3], np.array([self.settings["label_color"]], np.uint8)])

    def apply_settings(self):
        s = self.settings
        self.palette = self._palette()
        bg = QtGui.QColor(*s["background"])
        self.plot.setBackground(bg)
        for it, c in zip(self.items, self.palette):
            it.setBrush(pg.mkBrush(int(c[0]), int(c[1]), int(c[2])))
            it.setSize(int(s["point_size"]))
        a = s["bev_axes"]
        self.plot.setLabel("bottom", a.split("-")[0] + " [m]")
        self.plot.setLabel("left", a.split("-")[1] + " [m]")
        if self.gl_view is not None:
            self.gl_view.setBackgroundColor(bg)
        use_3d = s["mode"] == "3d" and self.gl_view is not None
        self.stack.setCurrentWidget(self.gl_view if use_3d else self.plot)
        self.redraw()

    def set_points(self, xyz, bins):
        self.xyz, self.bins = xyz, bins
        self.redraw()

    def clear(self):
        self.set_points(np.zeros((0, 3)), np.zeros(0, np.int64))

    def redraw(self):
        s = self.settings
        if s["mode"] == "3d" and self.gl_view is not None:
            step = max(1, int(s["decimation_3d"]))
            pts, bins = self.xyz[::step], self.bins[::step]
            if len(pts) == 0:
                self.gl_item.setData(pos=np.zeros((1, 3), np.float32), color=(0, 0, 0, 0), size=int(s["point_size"]))
                return
            col = np.ones((len(pts), 4), np.float32)
            col[:, :3] = self.palette[bins] / 255.0
            self.gl_item.setData(pos=pts.astype(np.float32), color=col, size=int(s["point_size"]))
            return
        i, j = AXES.get(s["bev_axes"], (0, 1))
        for k, it in enumerate(self.items):
            sel = self.bins == k
            it.setData(x=self.xyz[sel, i], y=self.xyz[sel, j])


class ExportDialog(QtWidgets.QDialog):
    def __init__(self, parent, session, current):
        super().__init__(parent)
        self.setWindowTitle("Export")
        src = session.source
        stream = src.kind == "stream"
        last = src.n_frames - 1
        form = QtWidgets.QFormLayout(self)

        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Frames (.csv / .pcd / .ply)", "frames")
        if stream:
            self.kind.addItem(f"Stream (same format as the input: {src.fmt})", "stream")
        form.addRow("Output", self.kind)
        self.fmt = QtWidgets.QComboBox()
        self.fmt.addItems(["csv", "pcd", "ply"])
        form.addRow("Frame format", self.fmt)

        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("Current frame", "current")
        if stream:
            self.scope.addItem("All frames", "all")
            self.scope.addItem("Frame range", "range")
        form.addRow("Frames", self.scope)
        self.start = QtWidgets.QSpinBox(); self.start.setRange(0, last); self.start.setValue(current)
        self.end = QtWidgets.QSpinBox(); self.end.setRange(0, last); self.end.setValue(last)
        row = QtWidgets.QHBoxLayout(); row.addWidget(self.start); row.addWidget(QtWidgets.QLabel("to")); row.addWidget(self.end)
        form.addRow("Range (start, end)", row)

        self.simulate = QtWidgets.QCheckBox("Apply the simulation (off: convert the input only)")
        self.simulate.setChecked(True)
        form.addRow(self.simulate)
        self.label = QtWidgets.QCheckBox("Write a label for each point (0 unchanged, 2 noise)")
        self.label.setChecked(True)
        form.addRow(self.label)
        self.label_image = QtWidgets.QCheckBox("Write label images (PNG; 0 unchanged, 1 removed, 2 noise)")
        form.addRow(self.label_image)

        self.dir = QtWidgets.QLineEdit(str(Path(src.path).parent))
        browse = QtWidgets.QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row = QtWidgets.QHBoxLayout(); row.addWidget(self.dir, 1); row.addWidget(browse)
        form.addRow("Create the output folder in", row)
        self.note = QtWidgets.QLabel()
        form.addRow(self.note)

        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)
        for w in (self.kind, self.scope):
            w.currentIndexChanged.connect(self._update)
        self.simulate.toggled.connect(self._update)
        self._update()

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output location", self.dir.text())
        if d:
            self.dir.setText(d)

    def _update(self):
        frames = self.kind.currentData() == "frames"
        self.fmt.setEnabled(frames)
        self.label.setEnabled(frames and self.simulate.isChecked())
        self.label_image.setEnabled(frames and self.simulate.isChecked())
        ranged = self.scope.currentData() == "range"
        self.start.setEnabled(ranged)
        self.end.setEnabled(ranged)
        self.note.setText("" if frames else "Labels cannot be embedded in a stream. To get labels, export frames.")

    def frames(self, current, n):
        scope = self.scope.currentData()
        if scope == "current":
            return [current]
        if scope == "all":
            return list(range(n))
        lo, hi = sorted((self.start.value(), self.end.value()))
        return list(range(lo, hi + 1))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LiDAR Random Noise Attack Simulator")
        self.resize(1400, 850)
        self.session = Session()
        self.current = 0
        self._building = True

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        self.ribbon = QtWidgets.QTabWidget()
        self.ribbon.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.ribbon.addTab(self._file_tab(), "File")
        self.ribbon.addTab(self._model_tab(), "Model")
        self.ribbon.addTab(self._sim_tab(), "Simulation")
        self.ribbon.addTab(self._view_tab(), "View")
        root.addWidget(self.ribbon)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.before = PointView("Before simulation", self.session.app.view)
        self.after = PointView("After simulation", self.session.app.view)
        split.addWidget(self.before)
        split.addWidget(self.after)
        root.addWidget(split, 1)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        self.frame_label = QtWidgets.QLabel("frame - / -")
        row = QtWidgets.QHBoxLayout(); row.addWidget(self.slider, 1); row.addWidget(self.frame_label)
        root.addLayout(row)

        self.btn_run = QtWidgets.QPushButton("Run current frame")
        self.btn_run_all = QtWidgets.QPushButton("Run all frames")
        self.btn_export = QtWidgets.QPushButton("Export...")
        self.btn_prev = QtWidgets.QPushButton("\u25c0")
        self.btn_play = QtWidgets.QPushButton("\u25b6 / \u275a\u275a")
        self.btn_next = QtWidgets.QPushButton("\u25b6\u2758")
        self.legend = QtWidgets.QLabel()
        self.legend.setTextFormat(QtCore.Qt.RichText)
        self.btn_run.clicked.connect(self.run_current)
        self.btn_run_all.clicked.connect(lambda: self.run_frames(range(self._n())))
        self.btn_export.clicked.connect(self.export)
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_play.clicked.connect(self.toggle_play)
        row = QtWidgets.QHBoxLayout()
        for w in (self.btn_run, self.btn_run_all, self.btn_export, self.btn_prev, self.btn_play, self.btn_next):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.legend)
        root.addLayout(row)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._building = False
        self._sync_conditions()
        self._update_enabled()
        self._update_legend(None)

    # ------------------------------------------------------------ ribbon --
    def _bar(self, *widgets):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        for x in widgets:
            if isinstance(x, str):
                lay.addWidget(QtWidgets.QLabel(x))
            else:
                lay.addWidget(x)
        lay.addStretch(1)
        return w

    def _file_tab(self):
        b_open = QtWidgets.QPushButton("Open...")
        b_open_dir = QtWidgets.QPushButton("Open ROS 2 bag folder...")
        b_save = QtWidgets.QPushButton("Save (export)...")
        b_quit = QtWidgets.QPushButton("Quit")
        b_open.clicked.connect(self.open_file)
        b_open_dir.clicked.connect(self.open_folder)
        b_save.clicked.connect(self.export)
        b_quit.clicked.connect(self.close)
        self.btn_save = b_save
        return self._bar(b_open, b_open_dir, b_save, b_quit)

    def _model_tab(self):
        self.cmb_sensor = QtWidgets.QComboBox()
        for p in self.session.sensor_files:
            self.cmb_sensor.addItem(config.load_sensor(p).name, str(p))
        self.cmb_model = QtWidgets.QComboBox()
        for p in self.session.model_files:
            self.cmb_model.addItem(config.load_attack_model(p).name, str(p))
        b_app = QtWidgets.QPushButton("Application settings file...")
        self.lbl_app = QtWidgets.QLabel(str(self.session.app.path))
        self.cmb_sensor.currentIndexChanged.connect(self.change_sensor)
        self.cmb_model.currentIndexChanged.connect(self.change_model)
        b_app.clicked.connect(self.change_app_settings)
        return self._bar("LiDAR model", self.cmb_sensor, "Attack model", self.cmb_model, b_app, self.lbl_app)

    def _sim_tab(self):
        self.sp_dir = QtWidgets.QDoubleSpinBox(); self.sp_dir.setRange(0, 360); self.sp_dir.setDecimals(1); self.sp_dir.setSuffix(" deg")
        self.sp_width = QtWidgets.QDoubleSpinBox(); self.sp_width.setRange(0, 360); self.sp_width.setDecimals(1); self.sp_width.setSuffix(" deg")
        self.chk_all = QtWidgets.QCheckBox("all frames")
        self.sp_a0 = QtWidgets.QSpinBox(); self.sp_a1 = QtWidgets.QSpinBox()
        self.sp_r0 = QtWidgets.QSpinBox(); self.sp_r1 = QtWidgets.QSpinBox()
        b_range = QtWidgets.QPushButton("Run range")
        b_save = QtWidgets.QPushButton("Save conditions to config...")
        self.lbl_seed = QtWidgets.QLabel()
        for w in (self.sp_dir, self.sp_width):
            w.valueChanged.connect(self.conditions_changed)
        for w in (self.sp_a0, self.sp_a1):
            w.valueChanged.connect(self.conditions_changed)
        self.chk_all.toggled.connect(self.conditions_changed)
        b_range.clicked.connect(lambda: self.run_frames(range(min(self.sp_r0.value(), self.sp_r1.value()),
                                                              max(self.sp_r0.value(), self.sp_r1.value()) + 1)))
        b_save.clicked.connect(self.save_conditions)
        self.btn_range = b_range
        return self._bar("Attack direction", self.sp_dir, "Attack width", self.sp_width,
                         "Attack frames", self.chk_all, self.sp_a0, "to", self.sp_a1,
                         "|  Compute frames", self.sp_r0, "to", self.sp_r1, b_range, b_save, self.lbl_seed)

    def _view_tab(self):
        v = self.session.app.view
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItem("2D bird's-eye view", "bev")
        self.cmb_mode.addItem("3D viewer" if gl is not None else "3D viewer (needs PyOpenGL)", "3d")
        self.cmb_mode.setCurrentIndex(1 if v["mode"] == "3d" and gl is not None else 0)
        self.cmb_axes = QtWidgets.QComboBox(); self.cmb_axes.addItems(list(AXES))
        self.cmb_axes.setCurrentText(v["bev_axes"])
        self.sp_dec = QtWidgets.QSpinBox(); self.sp_dec.setRange(1, 100); self.sp_dec.setValue(int(v["decimation_3d"]))
        self.sp_size = QtWidgets.QSpinBox(); self.sp_size.setRange(1, 10); self.sp_size.setValue(int(v["point_size"]))
        b_bg = QtWidgets.QPushButton("Background colour...")
        b_lab = QtWidgets.QPushButton("Label colour...")
        self.cmb_mode.currentIndexChanged.connect(self.view_changed)
        self.cmb_axes.currentIndexChanged.connect(self.view_changed)
        self.sp_dec.valueChanged.connect(self.view_changed)
        self.sp_size.valueChanged.connect(self.view_changed)
        b_bg.clicked.connect(lambda: self.pick_colour("background"))
        b_lab.clicked.connect(lambda: self.pick_colour("label_color"))
        return self._bar("Display", self.cmb_mode, "BEV axes", self.cmb_axes, "3D: draw every n-th point", self.sp_dec,
                         "Point size", self.sp_size, b_bg, b_lab)

    # ------------------------------------------------------------- helpers --
    def _n(self):
        return self.session.source.n_frames if self.session.source else 0

    def error(self, text):
        QtWidgets.QMessageBox.critical(self, "Error", text)

    def _update_enabled(self):
        loaded = self.session.source is not None
        stream = loaded and self.session.source.kind == "stream"
        for w in (self.btn_run, self.btn_run_all, self.btn_export, self.btn_save, self.btn_range):
            w.setEnabled(loaded)
        for w in (self.slider, self.btn_prev, self.btn_play, self.btn_next):
            w.setEnabled(stream)
        last = max(self._n() - 1, 0)
        self._building = True
        self.slider.setRange(0, last)
        for w in (self.sp_a0, self.sp_a1, self.sp_r0, self.sp_r1):
            w.setRange(0, last)
        self._building = False

    def _sync_conditions(self):
        c = self.session.cond
        self._building = True
        self.sp_dir.setValue(c.theta_c_deg)
        self.sp_width.setValue(c.Theta_a_deg)
        whole = c.frame_start is None and c.frame_end is None
        self.chk_all.setChecked(whole)
        last = max(self._n() - 1, 0)
        self.sp_a0.setValue(c.frame_start or 0)
        self.sp_a1.setValue(last if c.frame_end is None else min(c.frame_end, last))
        self.sp_r1.setValue(last)
        self.sp_a0.setEnabled(not whole)
        self.sp_a1.setEnabled(not whole)
        self.lbl_seed.setText(f"seed {self.session.app.seed} (application settings)")
        self._building = False

    def _update_legend(self, result):
        c = self.session.app.view["label_color"]
        text = (f"<span style='color: rgb({c[0]},{c[1]},{c[2]})'>\u25a0</span> simulated (noise) points &nbsp; "
                "<span style='color:#440154'>\u25a0</span><span style='color:#21918c'>\u25a0</span>"
                "<span style='color:#fde725'>\u25a0</span> intensity (height when the file has none)")
        if result is not None:
            text += f" &nbsp; | noise {int((result.label_image == 2).sum())}, removed {int((result.label_image == 1).sum())}"
        self.legend.setText(text)

    # --------------------------------------------------------------- files --
    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open", "", "Point clouds (*.csv *.pcd *.ply *.pcap *.bag *.db3);;All files (*)")
        if path:
            self.load(path)

    def open_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open ROS 2 bag folder")
        if path:
            self.load(path)

    def load(self, path):
        self.timer.stop()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            src = self.session.open(path)
        except (loader.LoadError, config.ConfigError) as exc:      # loading is cancelled; the old file stays
            QtWidgets.QApplication.restoreOverrideCursor()
            self.error(str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.current = 0
        self._update_enabled()
        self._sync_conditions()
        self.slider.setValue(0)
        self.show_frame(0)
        self.statusBar().showMessage(f"{src.path}  ({src.fmt}, {src.n_frames} frame(s))")
        for w in src.warnings:
            QtWidgets.QMessageBox.warning(self, "Warning", w)

    # -------------------------------------------------------------- frames --
    def show_frame(self, index=None):
        if self._building or self.session.source is None:
            return
        self.current = self.current if index is None else int(index)
        try:
            frame, _ = self.session.frame(self.current)
        except loader.LoadError as exc:
            self.timer.stop()
            self.error(str(exc))
            return
        self.before.set_points(frame.xyz, colour_bins(frame.xyz, frame.intensity, None))
        result = self.session.results.get(self.current)
        if result is None:
            self.after.clear()
        else:
            xyz, inten, label = exporter.assemble(frame, result)
            self.after.set_points(xyz, colour_bins(xyz, inten, label))
        self._update_legend(result)
        self.frame_label.setText(f"frame {self.current} / {self._n() - 1}")

    def step(self, d):
        if self._n():
            self.slider.setValue(int(np.clip(self.current + d, 0, self._n() - 1)))

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start(int(1000 / max(self.session.app.playback_fps, 1)))

    def _tick(self):
        if self.current >= self._n() - 1:
            self.timer.stop()
        else:
            self.step(1)

    # ---------------------------------------------------------- simulation --
    def run_current(self):
        self.run_frames([self.current])

    def run_frames(self, frames):
        frames = [f for f in frames if 0 <= f < self._n()]
        if not frames:
            return
        dlg = None
        if len(frames) > 1:
            dlg = QtWidgets.QProgressDialog("Simulating...", "Cancel", 0, len(frames), self)
            dlg.setWindowModality(QtCore.Qt.WindowModal)
        try:
            for k, f in enumerate(frames):
                self.session.run(f)
                if dlg is not None:
                    dlg.setValue(k + 1)
                    if dlg.wasCanceled():
                        break
        except (loader.LoadError, config.ConfigError) as exc:
            self.error(str(exc))
        finally:
            if dlg is not None:
                dlg.close()
        self.show_frame()

    def conditions_changed(self, *_):
        if self._building:
            return
        c = self.session.cond
        c.theta_c_deg, c.Theta_a_deg = self.sp_dir.value(), self.sp_width.value()
        whole = self.chk_all.isChecked()
        self.sp_a0.setEnabled(not whole)
        self.sp_a1.setEnabled(not whole)
        c.frame_start = None if whole else min(self.sp_a0.value(), self.sp_a1.value())
        c.frame_end = None if whole else max(self.sp_a0.value(), self.sp_a1.value())
        self.session.results.clear()               # results of the old conditions are no longer valid
        self.show_frame()

    def save_conditions(self):
        start = str(self.session.model.path or self.session.config_dir / "attack_model")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save conditions", start, "YAML (*.yaml)")
        if not path:
            return
        try:
            self.session.save_conditions(path)
        except OSError as exc:
            self.error(f"Cannot write {path}: {exc}")

    def change_sensor(self, *_):
        if self._building:
            return
        path = self.session.source.path if self.session.source else None
        try:
            self.session.set_sensor(self.cmb_sensor.currentData())
        except config.ConfigError as exc:
            self.error(str(exc))
            return
        self.before.clear(); self.after.clear()
        self._update_enabled()
        self._sync_conditions()
        if path is not None:
            self.load(path)                        # the range image depends on the model

    def change_model(self, *_):
        if self._building:
            return
        try:
            self.session.set_model(self.cmb_model.currentData())
            self.session.params()
        except config.ConfigError as exc:
            self.error(str(exc))
            return
        self._sync_conditions()
        self.show_frame()

    def change_app_settings(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Application settings", str(self.session.config_dir), "YAML (*.yaml)")
        if not path:
            return
        try:
            self.session.set_app_settings(path)
        except config.ConfigError as exc:
            self.error(str(exc))
            return
        self.lbl_app.setText(path)
        self.before.settings = self.after.settings = self.session.app.view
        self.before.apply_settings(); self.after.apply_settings()
        self._sync_conditions()
        self.show_frame()

    # ---------------------------------------------------------------- view --
    def view_changed(self, *_):
        if self._building:
            return
        v = self.session.app.view
        v["mode"] = self.cmb_mode.currentData()
        v["bev_axes"] = self.cmb_axes.currentText()
        v["decimation_3d"] = self.sp_dec.value()
        v["point_size"] = self.sp_size.value()
        self.before.apply_settings(); self.after.apply_settings()

    def pick_colour(self, key):
        v = self.session.app.view
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*v[key]), self)
        if c.isValid():
            v[key] = [c.red(), c.green(), c.blue()]
            self.before.apply_settings(); self.after.apply_settings()
            self._update_legend(self.session.results.get(self.current))

    # -------------------------------------------------------------- export --
    def export(self):
        if self.session.source is None:
            return
        self.timer.stop()
        dlg = ExportDialog(self, self.session, self.current)
        if not dlg.exec():
            return
        frames = dlg.frames(self.current, self._n())
        prog = QtWidgets.QProgressDialog("Exporting...", "Cancel", 0, len(frames), self)
        prog.setWindowModality(QtCore.Qt.WindowModal)

        def progress(done, total):
            prog.setValue(done)
            return not prog.wasCanceled()

        try:
            if dlg.kind.currentData() == "stream":
                out = exporter.export_stream(self.session, frames, dlg.dir.text(), dlg.simulate.isChecked(), progress)
            else:
                out = exporter.export_frames(self.session, frames, dlg.fmt.currentText(), dlg.dir.text(),
                                             simulate=dlg.simulate.isChecked(),
                                             with_label=dlg.label.isChecked() and dlg.simulate.isChecked(),
                                             with_label_image=dlg.label_image.isChecked(), progress=progress)
        except (exporter.ExportError, loader.LoadError, OSError) as exc:
            prog.close()
            self.error(str(exc))
            return
        prog.close()
        self.show_frame()
        QtWidgets.QMessageBox.information(self, "Export", f"Written to:\n{out}")


def run(argv=None):
    import sys
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    try:
        win = MainWindow()
    except config.ConfigError as exc:
        QtWidgets.QMessageBox.critical(None, "Error", str(exc))
        return 1
    win.show()
    args = app.arguments()
    if len(args) > 1:
        win.load(args[1])
    return app.exec()

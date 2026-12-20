"""State shared by the user interface: loaded file, models, conditions, results."""
from __future__ import annotations

from pathlib import Path

from . import config
from .connectors import loader
from .sim_engine.sim_engine import SimParams, SimResult, simulate


class Session:
    def __init__(self, config_dir=config.CONFIG_DIR):
        self.config_dir = Path(config_dir)
        self.app = config.load_app_settings(self.config_dir / "app-settings.yaml")
        self.sensor_files = config.list_yaml(self.config_dir / "sensors")
        self.model_files = config.list_yaml(self.config_dir / "attack_model")
        if not self.sensor_files or not self.model_files:
            raise config.ConfigError(f"No sensor or attack-model files under {self.config_dir}")
        self.sensor = config.load_sensor(self.sensor_files[0])
        self.model = config.load_attack_model(self.model_files[0])
        self.cond = self.model.default_conditions(self.sensor.name)
        self.source = None
        self.results: dict[int, SimResult] = {}
        self._frame_cache: dict[int, tuple] = {}

    # ----- models
    def set_sensor(self, path):
        self.sensor = config.load_sensor(path)
        self.cond = self.model.default_conditions(self.sensor.name)
        self.source = None                       # the range image depends on the sensor: load again
        self.invalidate()

    def set_model(self, path):
        self.model = config.load_attack_model(path)
        self.cond = self.model.default_conditions(self.sensor.name)
        self.invalidate()

    def set_app_settings(self, path):
        self.app = config.load_app_settings(path)
        self.invalidate()

    def save_conditions(self, path):
        config.save_attack_model(path, self.model, self.sensor.name, self.cond)

    def params(self) -> SimParams:
        s = self.model.for_sensor(self.sensor.name)
        return SimParams(P_m=self.model.P_m, a_m_per_ms=self.model.a_m_per_ms, b0_m=self.model.b0_m,
                         r_hi_m=float(s["r_hi_m"]), r_min_m=self.sensor.min_range_m,
                         pulse_range_m=float(s.get("pulse_range_m", s["r_hi_m"])),
                         success_rate=float(s["success_rate"]), theta_c_deg=self.cond.theta_c_deg,
                         Theta_a_deg=self.cond.Theta_a_deg, frame_start=self.cond.frame_start,
                         frame_end=self.cond.frame_end, seed=self.app.seed, sigma_m=self.sensor.range_sigma_m)

    # ----- data
    def open(self, path):
        src = loader.load(path, self.sensor, self.app)     # raises LoadError; the old file stays loaded
        self.source = src
        self.invalidate()
        return src

    def invalidate(self):
        self.results.clear()
        self._frame_cache.clear()

    def frame(self, index):
        if index not in self._frame_cache:
            if len(self._frame_cache) >= 4:
                self._frame_cache.pop(next(iter(self._frame_cache)))
            fr = self.source.get_frame(index)
            self._frame_cache[index] = (fr, loader.project(fr, self.sensor))
        return self._frame_cache[index]

    def run(self, index) -> SimResult:
        if index not in self.results:
            fr, ri = self.frame(index)
            self.results[index] = simulate(fr, ri, self.sensor, self.params(), fr.timestamp - self.source.t0)
        return self.results[index]

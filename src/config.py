"""Configuration files: sensors, attack-model presets, application settings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


class ConfigError(Exception):
    pass


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


@dataclass
class Sensor:
    name: str
    elevation_deg: np.ndarray        # by laser id
    azimuth_offset_deg: np.ndarray   # by laser id
    azimuth_resolution_deg: float
    frame_period_s: float
    min_range_m: float
    range_sigma_m: float
    distance_unit_m: float
    product_id: int

    def __post_init__(self):
        self.elevation_deg = np.asarray(self.elevation_deg, float)
        self.azimuth_offset_deg = np.asarray(self.azimuth_offset_deg, float)
        if len(self.elevation_deg) != len(self.azimuth_offset_deg) or len(self.elevation_deg) < 2:
            raise ConfigError(f"{self.name}: elevation_deg and azimuth_offset_deg must have the same length")
        self.H = len(self.elevation_deg)
        self.W = int(round(360.0 / self.azimuth_resolution_deg))
        # image row 0 is the lowest laser
        self.row_to_laser = np.argsort(self.elevation_deg, kind="stable")
        self.laser_to_row = np.argsort(self.row_to_laser)
        self.row_elev = self.elevation_deg[self.row_to_laser]
        self.row_azoff = self.azimuth_offset_deg[self.row_to_laser]
        e = self.row_elev
        self.bounds = np.concatenate([[e[0] - (e[1] - e[0]) / 2], (e[:-1] + e[1:]) / 2,
                                      [e[-1] + (e[-1] - e[-2]) / 2]])


def load_sensor(path) -> Sensor:
    d = _read(path)
    try:
        return Sensor(name=str(d["name"]), elevation_deg=d["elevation_deg"],
                      azimuth_offset_deg=d.get("azimuth_offset_deg", [0.0] * len(d["elevation_deg"])),
                      azimuth_resolution_deg=float(d["azimuth_resolution_deg"]),
                      frame_period_s=float(d.get("frame_period_s", 0.1)),
                      min_range_m=float(d["min_range_m"]), range_sigma_m=float(d["range_sigma_m"]),
                      distance_unit_m=float(d.get("distance_unit_m", 0.002)),
                      product_id=int(d.get("product_id", 0)))
    except KeyError as exc:
        raise ConfigError(f"{path}: missing key {exc}") from exc


@dataclass
class Conditions:
    """Attack conditions the user can change while the application runs."""
    theta_c_deg: float = 180.0
    Theta_a_deg: float = 85.8
    frame_start: int | None = None
    frame_end: int | None = None


@dataclass
class AttackModel:
    name: str
    P_m: float
    a_m_per_ms: float
    b0_m: float
    sensors: dict
    defaults: dict = field(default_factory=dict)
    path: Path | None = None

    def for_sensor(self, sensor_name):
        if sensor_name not in self.sensors:
            raise ConfigError(f"Preset '{self.name}' has no values for sensor {sensor_name}")
        return self.sensors[sensor_name]

    def default_conditions(self, sensor_name) -> Conditions:
        d = self.defaults
        width = d.get("Theta_a_deg", 85.8)
        if isinstance(width, dict):
            width = width.get(sensor_name, 85.8)
        return Conditions(float(d.get("theta_c_deg", 180.0)), float(width), d.get("frame_start"), d.get("frame_end"))


def load_attack_model(path) -> AttackModel:
    d = _read(path)
    try:
        p = d["pattern"]
        return AttackModel(name=str(d["name"]), P_m=float(p["P_m"]), a_m_per_ms=float(p["a_m_per_ms"]),
                           b0_m=float(p.get("b0_m", 0.0)), sensors=dict(d["sensors"]),
                           defaults=dict(d.get("defaults", {})), path=Path(path))
    except KeyError as exc:
        raise ConfigError(f"{path}: missing key {exc}") from exc


def save_attack_model(path, model: AttackModel, sensor_name: str, cond: Conditions):
    """Write the preset with the current conditions as its defaults."""
    width = model.defaults.get("Theta_a_deg", {})
    width = dict(width) if isinstance(width, dict) else {}
    width[sensor_name] = float(cond.Theta_a_deg)
    data = {"name": model.name,
            "pattern": {"P_m": model.P_m, "a_m_per_ms": model.a_m_per_ms, "b0_m": model.b0_m},
            "sensors": model.sensors,
            "defaults": {"theta_c_deg": float(cond.theta_c_deg), "Theta_a_deg": width,
                         "frame_start": cond.frame_start, "frame_end": cond.frame_end}}
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)


@dataclass
class AppSettings:
    seed: int = 0
    rosbag_topic: str = "/velodyne_points"
    playback_fps: float = 10.0
    view: dict = field(default_factory=dict)
    path: Path | None = None


def load_app_settings(path) -> AppSettings:
    d = _read(path)
    view = {"mode": "bev", "bev_axes": "x-y", "decimation_3d": 1, "background": [0, 0, 0],
            "label_color": [255, 0, 0], "point_size": 2}
    view.update(d.get("view") or {})
    return AppSettings(seed=int(d.get("seed", 0)), rosbag_topic=str(d.get("rosbag_topic", "/velodyne_points")),
                       playback_fps=float(d.get("playback_fps", 10)), view=view, path=Path(path))


def list_yaml(directory):
    return sorted(Path(directory).glob("*.yaml"))

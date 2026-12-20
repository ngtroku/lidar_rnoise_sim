"""Data loader: files -> point cloud and range image.

Supported: .csv, .pcd, .ply (one frame each), .pcap (Velodyne data packets),
rosbag of ROS 1 / ROS 2 (sensor_msgs/PointCloud2, through the rosbags library).
"""
from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class LoadError(Exception):
    """The file could not be loaded; the message is shown to the user."""


@dataclass
class Frame:
    index: int
    timestamp: float                   # seconds
    xyz: np.ndarray                    # (N, 3) float64
    intensity: np.ndarray | None       # (N,) uint8, or None when the file has none
    rows: np.ndarray | None = None     # pixel of each point when the format gives it (pcap)
    cols: np.ndarray | None = None
    raw: dict | None = None            # format-specific data needed to write the stream back


@dataclass
class RangeImage:
    r: np.ndarray      # (H, W) distance, 0 where there is no point
    m: np.ndarray      # (H, W) bool, a point exists
    src: np.ndarray    # (H, W) index of the input point, -1 where there is none (internal)


def project(frame: Frame, sensor) -> RangeImage:
    """Point cloud -> range image. Points that fall in no pixel, and all but the
    nearest point of a pixel, are treated as 'nothing measured'."""
    xyz = frame.xyz
    H, W = sensor.H, sensor.W
    r = np.linalg.norm(xyz, axis=1)
    ok = r > 0
    if frame.rows is not None:
        rows, cols = frame.rows, frame.cols
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            el = np.degrees(np.arcsin(np.where(ok, xyz[:, 2] / np.where(ok, r, 1.0), 0.0)))
        az = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1])) % 360.0
        rows = np.searchsorted(sensor.bounds, el, side="right") - 1
        ok &= (rows >= 0) & (rows < H)
        rows = np.clip(rows, 0, H - 1)
        cols = np.floor(((az - sensor.row_azoff[rows]) % 360.0) / sensor.azimuth_resolution_deg).astype(np.int64) % W
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(-r[idx], kind="stable")]       # far first, so the nearest is written last
    R = np.zeros(H * W, np.float32)
    S = np.full(H * W, -1, np.int32)
    flat = rows[order].astype(np.int64) * W + cols[order]
    R[flat] = r[order]
    S[flat] = order
    S = S.reshape(H, W)
    return RangeImage(R.reshape(H, W), S >= 0, S)


def _clean(xyz, intensity):
    """Reading rules shared by every format."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    keep = np.isfinite(xyz).all(axis=1)                   # drop points with NaN / inf coordinates
    xyz = xyz[keep]
    if intensity is not None:
        i = np.nan_to_num(np.asarray(intensity, np.float64)[keep], nan=0.0, posinf=255.0, neginf=0.0)
        intensity = np.clip(np.rint(i), 0, 255).astype(np.uint8)   # round, clip to 0..255
    if len(xyz) == 0:
        raise LoadError("The file contains no points.")
    return xyz, intensity


# ------------------------------------------------------------------ stills --
CSV_NAMES = (("x", "y", "z"), ("Points_0", "Points_1", "Points_2"))


def read_csv(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:       # utf-8-sig removes a BOM
            header = fh.readline()
            if not header.strip():
                raise LoadError("The CSV file is empty.")
            names = [c.strip() for c in header.strip().split(",")]
            cols = None
            for cand in CSV_NAMES:                                      # case-sensitive
                if all(c in names for c in cand):
                    cols = [names.index(c) for c in cand]
                    break
            if cols is None:
                raise LoadError("Invalid column names. Expected 'x, y, z' or 'Points_0, Points_1, Points_2' "
                                f"(case-sensitive); found: {', '.join(names[:12])}")
            has_i = "intensity" in names
            use = cols + ([names.index("intensity")] if has_i else [])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")                     # an empty table is reported below
                    data = np.loadtxt(fh, delimiter=",", usecols=use, ndmin=2, dtype=np.float64)
            except ValueError as exc:
                raise LoadError(f"The CSV file has cells that are not numbers: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise LoadError(f"The file is not a text CSV: {exc}") from exc
    if data.shape[0] == 0:
        raise LoadError("The file contains no points.")
    return data[:, :3], (data[:, 3] if has_i else None)


_PCD_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
              ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def read_pcd(path):
    raw = Path(path).read_bytes()
    k = raw.find(b"DATA ")
    end = raw.find(b"\n", k)
    if k < 0 or end < 0:
        raise LoadError("Not a PCD file: no DATA line in the header.")
    head = {}
    for line in raw[:end].decode("ascii", "replace").splitlines():
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            head[parts[0]] = parts[1:]
    try:
        fields, sizes, types = head["FIELDS"], [int(v) for v in head["SIZE"]], head["TYPE"]
        counts = [int(v) for v in head.get("COUNT", ["1"] * len(fields))]
        n = int(head["POINTS"][0]) if "POINTS" in head else int(head["WIDTH"][0]) * int(head["HEIGHT"][0])
        mode = head["DATA"][0]
    except (KeyError, ValueError, IndexError) as exc:
        raise LoadError(f"Invalid PCD header: {exc}") from exc
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise LoadError("Invalid PCD header: FIELDS, SIZE, TYPE and COUNT have different lengths.")
    if not all(c in fields for c in "xyz"):
        raise LoadError("The PCD file has no x, y, z fields.")
    try:
        dt = np.dtype([(f, _PCD_TYPES[(t, s)], (c,)) if c != 1 else (f, _PCD_TYPES[(t, s)])
                       for f, t, s, c in zip(fields, types, sizes, counts)])
    except KeyError as exc:
        raise LoadError(f"Unsupported PCD field type {exc}.") from exc
    body = raw[end + 1:]
    if mode == "binary":
        if len(body) < n * dt.itemsize:
            raise LoadError("The PCD file is truncated: fewer bytes than POINTS requires.")
        arr = np.frombuffer(body, dt, count=n)
    elif mode == "ascii":
        try:
            tab = np.loadtxt(body.decode("ascii", "replace").splitlines(), ndmin=2, dtype=np.float64)
        except ValueError as exc:
            raise LoadError(f"Invalid PCD data: {exc}") from exc
        if tab.shape[0] < n or tab.shape[1] != sum(counts):
            raise LoadError("The PCD data does not match its header.")
        pos = np.cumsum([0] + counts)
        arr = {f: tab[:n, pos[i]] for i, f in enumerate(fields)}
    else:
        raise LoadError(f"PCD DATA '{mode}' is not supported (use ascii or binary).")
    xyz = np.column_stack([np.asarray(arr[c], np.float64) for c in "xyz"])
    return xyz, (np.asarray(arr["intensity"], np.float64) if "intensity" in fields else None)


_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}


def read_ply(path):
    raw = Path(path).read_bytes()
    if not raw.startswith(b"ply"):
        raise LoadError("Not a PLY file.")
    k = raw.find(b"end_header")
    end = raw.find(b"\n", k)
    if k < 0 or end < 0:
        raise LoadError("Invalid PLY header: no end_header.")
    fmt, n, props, in_vertex, seen_other = None, None, [], False, False
    for line in raw[:k].decode("ascii", "replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            in_vertex = p[1] == "vertex"
            if in_vertex:
                if seen_other:
                    raise LoadError("PLY files whose first element is not 'vertex' are not supported.")
                n = int(p[2])
            else:
                seen_other = seen_other or n is None
        elif p[0] == "property" and in_vertex:
            if p[1] == "list" or p[1] not in _PLY_TYPES:
                raise LoadError(f"Unsupported PLY vertex property: {' '.join(p[1:])}")
            props.append((p[2], _PLY_TYPES[p[1]]))
    if fmt is None or n is None:
        raise LoadError("Invalid PLY header.")
    names = [q[0] for q in props]
    if not all(c in names for c in "xyz"):
        raise LoadError("The PLY file has no x, y, z properties.")
    body = raw[end + 1:]
    if fmt in ("binary_little_endian", "binary_big_endian"):
        e = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(nm, e + t if t[1] != "1" else t) for nm, t in props])
        if len(body) < n * dt.itemsize:
            raise LoadError("The PLY file is truncated: fewer bytes than 'element vertex' requires.")
        arr = np.frombuffer(body, dt, count=n)
    elif fmt == "ascii":
        try:
            tab = np.loadtxt(body.decode("ascii", "replace").splitlines()[:n], ndmin=2, dtype=np.float64)
        except ValueError as exc:
            raise LoadError(f"Invalid PLY data: {exc}") from exc
        if tab.shape[0] < n or tab.shape[1] < len(props):
            raise LoadError("The PLY data does not match its header.")
        arr = {nm: tab[:, i] for i, nm in enumerate(names)}
    else:
        raise LoadError(f"Unsupported PLY format '{fmt}'.")
    xyz = np.column_stack([np.asarray(arr[c], np.float64) for c in "xyz"])
    return xyz, (np.asarray(arr["intensity"], np.float64) if "intensity" in names else None)


# ----------------------------------------------------------------- sources --
@dataclass
class Source:
    path: Path
    fmt: str                 # csv | pcd | ply | pcap | rosbag1 | rosbag2
    kind: str                # still | stream
    n_frames: int = 1
    warnings: list = field(default_factory=list)
    t0: float = 0.0

    @property
    def stem(self):
        return self.path.stem if self.path.suffix else self.path.name

    def get_frame(self, index) -> Frame:
        raise NotImplementedError


class StillSource(Source):
    def __init__(self, path, fmt, xyz, intensity):
        super().__init__(Path(path), fmt, "still", 1)
        self._xyz, self._intensity = xyz, intensity
        if intensity is None:
            self.warnings.append("The file has no intensity. Points are coloured by height.")

    def get_frame(self, index=0):
        return Frame(0, 0.0, self._xyz, self._intensity)


_PCAP_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
               b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}
SEQ_US, FIRING_US = 55.296, 2.304


class PcapSource(Source):
    """Velodyne data packets (UDP payload of 1206 bytes), single return."""

    def __init__(self, path, sensor):
        super().__init__(Path(path), "pcap", "stream")
        self.sensor = sensor
        buf = Path(path).read_bytes()
        if len(buf) < 24 or buf[:4] not in _PCAP_MAGIC:
            raise LoadError("Not a pcap file (pcapng is not supported).")
        e, scale = _PCAP_MAGIC[buf[:4]]
        if struct.unpack_from(e + "I", buf, 20)[0] != 1:
            raise LoadError("Only Ethernet captures are supported.")
        pos, n = 24, len(buf)
        recs, offs, times, rec_of_pkt = [], [], [], []
        while pos < n:
            if pos + 16 > n:
                raise LoadError("The pcap file is truncated (incomplete packet header).")
            ts_s, ts_f, incl, _ = struct.unpack_from(e + "IIII", buf, pos)
            p = pos + 16
            if p + incl > n:
                raise LoadError("The pcap file is truncated (incomplete packet).")
            recs.append((pos, 16 + incl))
            pos = p + incl
            if incl < 42:
                continue
            et, ip = buf[p + 12:p + 14], p + 14
            if et == b"\x81\x00":
                et, ip = buf[p + 16:p + 18], p + 18
            if et != b"\x08\x00" or buf[ip + 9] != 17:
                continue
            udp = ip + (buf[ip] & 0x0F) * 4
            pl = udp + 8
            if int.from_bytes(buf[udp + 4:udp + 6], "big") - 8 != 1206 or pl + 1206 > p + incl:
                continue
            if buf[pl:pl + 2] != b"\xff\xee":
                continue
            offs.append(pl)
            times.append(ts_s + ts_f * scale)
            rec_of_pkt.append(len(recs) - 1)
        if not offs:
            raise LoadError("The pcap file contains no Velodyne data packets.")
        mode, product = buf[offs[0] + 1204], buf[offs[0] + 1205]
        if mode == 0x39:
            raise LoadError("Dual-return captures are not supported.")
        if sensor.product_id and product != sensor.product_id:
            raise LoadError(f"The capture is from another sensor model (product id 0x{product:02x}); "
                            f"the selected model is {sensor.name}. Change the LiDAR model and load again.")
        self.buf = buf
        self.arr = np.frombuffer(buf, np.uint8)
        self.recs = recs
        self.rec_of_pkt = np.array(rec_of_pkt)
        offs = np.array(offs, np.int64)
        blk = (offs[:, None] + 100 * np.arange(12)[None, :]).ravel()
        az = self.arr[blk + 2].astype(np.int64) | (self.arr[blk + 3].astype(np.int64) << 8)
        d = np.diff(az)
        self.frame_of_blk = np.concatenate([[0], np.cumsum(d < -18000)])
        gap = np.concatenate([d % 36000, [0]]).astype(np.float64)
        gap[-1] = gap[-2] if len(gap) > 1 else 0.0
        med = np.median(gap)
        gap[(gap > 500) | (gap <= 0)] = med                     # lost packets: fall back to the usual step
        self.blk, self.blk_az, self.blk_gap = blk, az / 100.0, gap / 100.0
        self.pkt_of_blk = np.repeat(np.arange(len(offs)), 12)
        self.pkt_time = np.array(times)
        self.n_frames = int(self.frame_of_blk[-1]) + 1
        self.t0 = float(self.pkt_time[0])

    def get_frame(self, index):
        s = self.sensor
        b = np.nonzero(self.frame_of_blk == index)[0]
        k = np.arange(32)
        rec = self.blk[b][:, None] + 4 + 3 * k[None, :]
        dist = self.arr[rec].astype(np.int64) | (self.arr[rec + 1].astype(np.int64) << 8)
        inten = self.arr[rec + 2]
        if s.H == 16:
            laser = k % 16
            frac = ((k // 16) * SEQ_US + laser * FIRING_US) / (2 * SEQ_US)
        else:
            laser = k % s.H
            frac = (k // 2) * FIRING_US / SEQ_US
        az_fire = (self.blk_az[b][:, None] + self.blk_gap[b][:, None] * frac[None, :]) % 360.0
        az = np.radians(az_fire + s.azimuth_offset_deg[laser][None, :])
        el = np.radians(np.broadcast_to(s.elevation_deg[laser], az.shape))
        r = dist * s.distance_unit_m
        rows = np.broadcast_to(s.laser_to_row[laser], az.shape)
        cols = np.floor(az_fire / s.azimuth_resolution_deg).astype(np.int64) % s.W
        v = dist > 0
        xyz = np.column_stack([(r * np.cos(el) * np.sin(az))[v], (r * np.cos(el) * np.cos(az))[v], (r * np.sin(el))[v]])
        raw = {"offset": rec.ravel(), "row": rows.ravel(), "col": cols.ravel(), "fir_of_point": np.nonzero(v.ravel())[0]}
        t = float(self.pkt_time[self.pkt_of_blk[b[0]]]) if len(b) else self.t0
        return Frame(index, t, xyz, inten[v].astype(np.uint8), rows[v], cols[v], raw)


_PC2_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def pointcloud2_dtype(msg):
    e = ">" if msg.is_bigendian else "<"
    names, formats, offsets = [], [], []
    for f in msg.fields:
        if f.datatype not in _PC2_TYPES:
            raise LoadError(f"Unsupported PointCloud2 field type {f.datatype} in '{f.name}'.")
        t = _PC2_TYPES[f.datatype]
        names.append(f.name)
        formats.append((e + t if t[1] != "1" else t) if f.count == 1 else ((e + t if t[1] != "1" else t), (f.count,)))
        offsets.append(f.offset)
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})


class RosbagSource(Source):
    """sensor_msgs/PointCloud2 in a ROS 1 bag or a ROS 2 (sqlite3) bag, read with rosbags."""

    def __init__(self, path, topic):
        path = Path(path)
        if path.suffix == ".db3":
            path = path.parent
        ros1 = path.is_file() and path.suffix == ".bag"
        super().__init__(path, "rosbag1" if ros1 else "rosbag2", "stream")
        try:
            from rosbags.highlevel import AnyReader
            from rosbags.typesys import Stores, get_typestore
        except ImportError as exc:
            raise LoadError("Reading rosbag files needs the 'rosbags' package (pip install rosbags).") from exc
        self.topic = topic
        self.typestore = get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.LATEST)
        try:
            self.reader = AnyReader([path], default_typestore=self.typestore)
            self.reader.open()
            conns = [c for c in self.reader.connections if c.topic == topic]
            if not conns:
                found = sorted({c.topic for c in self.reader.connections if c.msgtype.endswith("PointCloud2")})
                raise LoadError(f"Topic '{topic}' is not in the bag. PointCloud2 topics found: "
                                f"{', '.join(found) or 'none'}. Set rosbag_topic in the application settings.")
            if not conns[0].msgtype.endswith("PointCloud2"):
                raise LoadError(f"Topic '{topic}' is {conns[0].msgtype}, not sensor_msgs/PointCloud2.")
            self.msgtype = conns[0].msgtype
            self.messages = [(t, raw) for _, t, raw in self.reader.messages(connections=conns)]
        except LoadError:
            raise
        except Exception as exc:                                  # rosbags raises several error types
            raise LoadError(f"Cannot read the rosbag: {exc}") from exc
        if not self.messages:
            raise LoadError(f"Topic '{topic}' has no messages.")
        self.n_frames = len(self.messages)
        self.t0 = self.messages[0][0] * 1e-9
        self._no_intensity_warned = False

    def message(self, index):
        t, raw = self.messages[index]
        return t, self.reader.deserialize(raw, self.msgtype)

    def get_frame(self, index):
        t, msg = self.message(index)
        dt = pointcloud2_dtype(msg)
        pts = np.frombuffer(bytes(msg.data), dt, count=msg.width * msg.height)
        if not all(c in dt.names for c in "xyz"):
            raise LoadError("The PointCloud2 message has no x, y, z fields.")
        xyz = np.column_stack([pts[c].astype(np.float64) for c in "xyz"])
        inten = pts["intensity"].astype(np.float64) if "intensity" in dt.names else None
        keep = np.isfinite(xyz).all(axis=1)
        xyz, inten = _clean(xyz, inten)
        return Frame(index, t * 1e-9, xyz, inten, raw={"kept": np.nonzero(keep)[0]})


def load(path, sensor, app_settings=None) -> Source:
    """Open a file. Raises LoadError with a message for the user."""
    path = Path(path)
    if not path.exists():
        raise LoadError(f"File not found: {path}")
    ext = path.suffix.lower()
    try:
        if ext in (".csv", ".pcd", ".ply"):
            xyz, inten = {".csv": read_csv, ".pcd": read_pcd, ".ply": read_ply}[ext](path)
            xyz, inten = _clean(xyz, inten)
            return StillSource(path, ext[1:], xyz, inten)
        if ext == ".pcap":
            return PcapSource(path, sensor)
        if ext in (".bag", ".db3") or path.is_dir():
            src = RosbagSource(path, getattr(app_settings, "rosbag_topic", "/velodyne_points"))
            if src.get_frame(0).intensity is None:
                src.warnings.append("The point cloud has no intensity. Points are coloured by height.")
            return src
    except OSError as exc:
        raise LoadError(f"Cannot read the file: {exc}") from exc
    raise LoadError(f"Unsupported file type: '{ext or path.name}'.")

#!/usr/bin/env python3
"""Generate synthetic test data for the LiDAR noise-attack simulator GUI.

Everything is synthetic: a small scene (ground, walls, boxes, one moving box,
one retroreflective plate) is ray-cast with VLP-16 timing and geometry.
No recorded data is used.

    python3 tools/make_testdata.py --out tests/data --frames 10 --seed 0

Writes valid/, edge/, invalid/ and manifest.csv, then reads the valid files
back and prints whether they match what was written.
"""
import argparse
import csv
import struct
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- sensors --
# VLP-16: elevation by laser id, firing timing (single return, 10 Hz).
VLP16_ELEV = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)
SEQ_US = 55.296          # one firing sequence (16 lasers + recharge)
FIRING_US = 2.304        # between lasers
RPM = 600.0
AZ_PER_SEQ = 360.0 * RPM / 60.0 * SEQ_US * 1e-6        # 0.1990656 deg
AZ_PER_FIRING = 360.0 * RPM / 60.0 * FIRING_US * 1e-6  # 0.0082944 deg
DIST_UNIT = 0.002        # m per count in a VLP-16 data packet
MAX_RANGE = 100.0
MIN_RANGE = 0.5

# "VLP-32C-like": 32 lasers with unequal elevation and per-laser azimuth offset.
# Angles typed from memory, NOT checked against the manual: test data only.
VLP32C_LIKE_ELEV = np.array([
    -25.0, -1.0, -1.667, -15.639, -11.31, 0.0, -0.667, -8.843,
    -7.254, 0.333, -0.333, -6.148, -5.333, 1.333, 0.667, -4.0,
    -4.667, 1.667, 1.0, -3.667, -3.333, 3.333, 2.333, -2.667,
    -3.0, 7.0, 4.667, -2.333, -2.0, 15.0, 10.333, -1.333])
VLP32C_LIKE_AZOFF = np.array([
    1.4, -4.2, 1.4, -1.4, 1.4, -1.4, 4.2, -1.4,
    1.4, -4.2, 1.4, -1.4, 4.2, -1.4, 4.2, -1.4,
    1.4, -4.2, 1.4, -4.2, 4.2, -1.4, 1.4, -1.4,
    1.4, -1.4, 1.4, -4.2, 4.2, -1.4, 1.4, -1.4])

# ------------------------------------------------------------------ scene --
GROUND_Z = -1.5
# x0, x1, y0, y1, z0, z1, intensity, moves along +x
BOXES = [
    (-20.0, 20.0, 14.0, 14.5, GROUND_Z, 3.0, 90, False),    # long wall
    (10.0, 16.0, -12.0, -4.0, GROUND_Z, 6.0, 70, False),    # building
    (-6.0, -2.0, 5.0, 7.0, GROUND_Z, 0.1, 120, True),       # moving box, 1 m/s
    (3.0, 3.3, 6.0, 6.3, GROUND_Z, 4.0, 60, False),         # pole
    (2.6, 3.7, 5.9, 5.95, 0.2, 1.2, 255, False),            # retroreflective plate
    (-9.0, -8.0, -9.0, -3.0, GROUND_Z, 1.0, 45, False),     # low wall
]


def cast(az_deg, el_deg, shift, rng):
    """Range, intensity and validity for rays from the origin.

    Convention (Velodyne): azimuth clockwise from +y,
    x = r cos(el) sin(az), y = r cos(el) cos(az), z = r sin(el).
    """
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < 0, GROUND_Z / d[..., 2], np.inf)
        gx, gy = d[..., 0] * t, d[..., 1] * t
        inten = np.where(np.isfinite(t), 25 + 15 * ((np.floor(gx / 2) + np.floor(gy / 2)) % 2), 0.0)
        for x0, x1, y0, y1, z0, z1, val, moving in BOXES:
            dx = shift if moving else 0.0
            lo = np.array([x0 + dx, y0, z0])
            hi = np.array([x1 + dx, y1, z1])
            t1, t2 = lo / d, hi / d
            tn = np.minimum(t1, t2).max(-1)
            tf = np.maximum(t1, t2).min(-1)
            hit = (tn <= tf) & (tn > 0) & (tn < t)
            t = np.where(hit, tn, t)
            inten = np.where(hit, val, inten)
    valid = np.isfinite(t) & (t <= MAX_RANGE) & (t >= MIN_RANGE)
    r = np.where(valid, t + rng.normal(0, 0.02, t.shape), 0.0)
    noisy = np.clip(np.rint(inten + rng.normal(0, 3, t.shape)), 0, 254)
    inten = np.where(inten == 255, 255, noisy)          # the plate stays at 255
    return r, np.where(valid, inten, 0).astype(np.uint8), valid


def to_xyz(r, az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return (r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az), r * np.sin(el))


# ----------------------------------------------------------- VLP-16 stream --
def vlp16_stream(n_frames, rng):
    """Continuous firing sequences covering n_frames rotations."""
    n_packets = int(np.ceil(n_frames * 360.0 / AZ_PER_SEQ / 24))
    n_seq = n_packets * 24
    s = np.arange(n_seq)
    az_cum = s[:, None] * AZ_PER_SEQ + np.arange(16)[None, :] * AZ_PER_FIRING
    el = np.broadcast_to(VLP16_ELEV, az_cum.shape)
    frame = np.floor(s * AZ_PER_SEQ / 360.0).astype(int)
    r = np.zeros(az_cum.shape)
    inten = np.zeros(az_cum.shape, np.uint8)
    valid = np.zeros(az_cum.shape, bool)
    for f in np.unique(frame):
        m = frame == f
        r[m], inten[m], valid[m] = cast(az_cum[m] % 360.0, el[m], 0.1 * f, rng)
    counts = np.where(valid, np.rint(r / DIST_UNIT), 0).astype(np.uint16)
    t_us = s[:, None] * SEQ_US + np.arange(16)[None, :] * FIRING_US
    return dict(az=az_cum % 360.0, el=el, counts=counts, inten=inten, valid=valid,
                frame=frame, t_us=t_us, n_packets=n_packets)


def vlp16_payloads(st):
    out = []
    for p in range(st["n_packets"]):
        buf = bytearray()
        for b in range(12):
            s0 = p * 24 + 2 * b
            az100 = int(round(st["az"][s0, 0] * 100)) % 36000
            buf += b"\xff\xee" + struct.pack("<H", az100)
            for s in (s0, s0 + 1):
                for k in range(16):
                    buf += struct.pack("<HB", int(st["counts"][s, k]), int(st["inten"][s, k]))
        t0 = int(round(p * 24 * SEQ_US)) % 3_600_000_000
        buf += struct.pack("<I", t0) + b"\x37\x22"       # strongest return, VLP-16
        assert len(buf) == 1206
        out.append(bytes(buf))
    return out


def ip_checksum(h):
    s = sum(struct.unpack("!10H", h))
    s = (s & 0xFFFF) + (s >> 16)
    s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


def udp_frame(payload, port, ident):
    eth = b"\xff" * 6 + bytes.fromhex("607688000001") + b"\x08\x00"
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 28 + len(payload), ident & 0xFFFF, 0x4000, 255, 17, 0,
                     bytes([192, 168, 1, 201]), bytes([255, 255, 255, 255]))
    ip = ip[:10] + struct.pack("!H", ip_checksum(ip)) + ip[12:]
    udp = struct.pack("!HHHH", port, port, 8 + len(payload), 0)
    return eth + ip + udp + payload


def write_pcap(path, packets, t0=1_700_000_000.0):
    """packets: list of (time offset in s, port, payload)."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for i, (dt, port, payload) in enumerate(packets):
            fr = udp_frame(payload, port, i)
            ts = t0 + dt
            fh.write(struct.pack("<IIII", int(ts), int(round((ts % 1) * 1e6)) % 1_000_000, len(fr), len(fr)))
            fh.write(fr)


def read_vlp16_pcap(path):
    """Minimal reader used only to check what was written."""
    raw = Path(path).read_bytes()
    pos, counts, inten, az = 24, [], [], []
    while pos + 16 <= len(raw):
        _, _, n, _ = struct.unpack("<IIII", raw[pos:pos + 16])
        fr = raw[pos + 16:pos + 16 + n]
        pos += 16 + n
        if len(fr) != 42 + 1206 or struct.unpack("!H", fr[36:38])[0] != 2368:
            continue
        pl = fr[42:]
        for b in range(12):
            blk = pl[b * 100:(b + 1) * 100]
            assert blk[:2] == b"\xff\xee"
            az.append(struct.unpack("<H", blk[2:4])[0])
            rec = np.frombuffer(blk[4:], dtype=np.dtype([("d", "<u2"), ("i", "u1")]))
            counts.append(rec["d"].reshape(2, 16))
            inten.append(rec["i"].reshape(2, 16))
    return np.array(az), np.concatenate(counts), np.concatenate(inten)


# ----------------------------------------------------------- file writers --
def write_csv(path, header, cols, fmts, bom=False):
    with open(path, "w", newline="", encoding="utf-8-sig" if bom else "utf-8") as fh:
        fh.write(",".join(header) + "\n")
        np.savetxt(fh, np.column_stack(cols), delimiter=",", fmt=fmts)


def write_pcd(path, fields, cols, binary, width=None, height=1):
    n = len(cols[0])
    width = n if width is None else width
    head = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            f"FIELDS {' '.join(fields)}\nSIZE {' '.join(['4'] * len(fields))}\n"
            f"TYPE {' '.join(['F'] * len(fields))}\nCOUNT {' '.join(['1'] * len(fields))}\n"
            f"WIDTH {width}\nHEIGHT {height}\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\n"
            f"DATA {'binary' if binary else 'ascii'}\n")
    arr = np.column_stack(cols).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        if binary:
            fh.write(arr.tobytes())
        else:
            np.savetxt(fh, arr, fmt="%.4f")


def write_ply(path, fields, cols, binary):
    n = len(cols[0])
    head = ("ply\nformat " + ("binary_little_endian" if binary else "ascii") + " 1.0\n"
            "comment synthetic test data\n" + f"element vertex {n}\n"
            + "".join(f"property float {f}\n" for f in fields) + "end_header\n")
    arr = np.column_stack(cols).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        if binary:
            fh.write(arr.tobytes())
        else:
            np.savetxt(fh, arr, fmt="%.4f")


def read_pcd_or_ply(path):
    raw = Path(path).read_bytes()
    end = b"end_header\n" if raw.startswith(b"ply") else None
    if end:
        i = raw.index(end) + len(end)
        head = raw[:i].decode()
        nf = head.count("property float")
        binary = "binary_little_endian" in head
    else:
        i = raw.index(b"DATA ")
        i = raw.index(b"\n", i) + 1
        head = raw[:i].decode()
        nf = len(head.split("FIELDS ")[1].split("\n")[0].split())
        binary = "DATA binary" in head
    if binary:
        return np.frombuffer(raw[i:], "<f4").reshape(-1, nf)
    return np.loadtxt(raw[i:].decode().splitlines(), ndmin=2)


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    for sub in ("valid", "edge", "invalid"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []

    def note(rel, expect, n, text):
        rows.append((rel, expect, n, text))

    # --- stream and the first frame as a still
    st = vlp16_stream(a.frames, rng)
    payloads = vlp16_payloads(st)
    pk_dt = 24 * SEQ_US * 1e-6
    write_pcap(out / "valid/vlp16_stream.pcap", [(i * pk_dt, 2368, p) for i, p in enumerate(payloads)])
    note("valid/vlp16_stream.pcap", "正常", int(st["valid"].sum()),
         f"VLP-16のデータパケット{len(payloads)}個、約{a.frames}周。箱が1つ毎フレーム0.1 m動く")

    m = (st["frame"] == 0)[:, None] & st["valid"]
    r = st["counts"][m] * DIST_UNIT
    az, el = st["az"][m], st["el"][m]
    x, y, z = to_xyz(r, az, el)
    inten = st["inten"][m].astype(float)
    ring = np.broadcast_to(np.arange(16), st["valid"].shape)[m]
    t_us = st["t_us"][m]
    n = len(x)
    f4 = ["%.4f"] * 3

    write_csv(out / "valid/vlp16_frame_xyzi.csv", ["x", "y", "z", "intensity"], [x, y, z, inten], f4 + ["%d"])
    note("valid/vlp16_frame_xyzi.csv", "正常", n, "列名 x, y, z, intensity")
    write_csv(out / "valid/vlp16_frame_veloview.csv",
              ["Points_0", "Points_1", "Points_2", "adjustedtime", "azimuth", "distance_m", "intensity",
               "laser_id", "timestamp", "vertical_angle"],
              [x, y, z, t_us, np.rint(az * 100), r, inten, ring, t_us, el],
              f4 + ["%.3f", "%d", "%.3f", "%d", "%d", "%.3f", "%.1f"])
    note("valid/vlp16_frame_veloview.csv", "正常", n, "VeloViewの書き出しと同じ列名(Points_0〜2ほか)。値は合成")
    for binary in (False, True):
        tag = "binary" if binary else "ascii"
        write_pcd(out / f"valid/vlp16_frame_xyzi_{tag}.pcd", ["x", "y", "z", "intensity"], [x, y, z, inten], binary)
        note(f"valid/vlp16_frame_xyzi_{tag}.pcd", "正常", n, f"PCD v0.7、DATA {tag}")
        write_ply(out / f"valid/vlp16_frame_xyzi_{tag}.ply", ["x", "y", "z", "intensity"], [x, y, z, inten], binary)
        note(f"valid/vlp16_frame_xyzi_{tag}.ply", "正常", n, f"PLY、{tag}")

    # --- 32 lasers, unequal elevation, per-laser azimuth offset
    s32 = np.arange(int(360.0 / AZ_PER_SEQ))
    az32 = (s32[:, None] * AZ_PER_SEQ + VLP32C_LIKE_AZOFF[None, :]) % 360.0
    el32 = np.broadcast_to(VLP32C_LIKE_ELEV, az32.shape)
    r32, i32, v32 = cast(az32, el32, 0.0, rng)
    x32, y32, z32 = to_xyz(r32[v32], az32[v32], el32[v32])
    write_csv(out / "valid/vlp32c_like_frame_xyzi.csv", ["x", "y", "z", "intensity"],
              [x32, y32, z32, i32[v32]], f4 + ["%d"])
    write_pcd(out / "valid/vlp32c_like_frame_xyzi_binary.pcd", ["x", "y", "z", "intensity"],
              [x32, y32, z32, i32[v32].astype(float)], True)
    for ext in ("csv", "_binary.pcd"):
        name = "valid/vlp32c_like_frame_xyzi" + (".csv" if ext == "csv" else ext)
        note(name, "正常", int(v32.sum()), "32本・仰角が不等間隔・レーザごとの方位角ずれあり。角度表は記憶によるもので未照合")

    # --- edge cases
    e = out / "edge"
    write_csv(e / "vlp16_frame_xyz_only.csv", ["x", "y", "z"], [x, y, z], f4)
    note("edge/vlp16_frame_xyz_only.csv", "警告", n, "intensityなし → 警告を出し、高さで色付け")
    write_pcd(e / "vlp16_frame_xyz_only.pcd", ["x", "y", "z"], [x, y, z], True)
    note("edge/vlp16_frame_xyz_only.pcd", "警告", n, "intensityなしのPCD")
    azu, elu = rng.uniform(0, 360, 60000), rng.uniform(-40, 40, 60000)
    ru, _, vu = cast(azu, elu, 0.0, rng)
    xu, yu, zu = to_xyz(ru[vu], azu[vu], elu[vu])
    write_ply(e / "unorganized_xyz_only.ply", ["x", "y", "z"], [xu, yu, zu], True)
    note("edge/unorganized_xyz_only.ply", "警告", int(vu.sum()),
         "リング構造のない点群、仰角±40°(VLP-16の視野の外を含む)、intensityなし。距離画像への割り当ての確認用")
    write_csv(e / "vlp16_frame_float_intensity.csv", ["x", "y", "z", "intensity"],
              [x, y, z, np.clip(inten + rng.uniform(-0.5, 0.5, n), 0, 255)], f4 + ["%.2f"])
    note("edge/vlp16_frame_float_intensity.csv", "正常", n, "intensityが0〜255の非整数 → 丸めて整数に")
    write_csv(e / "vlp16_frame_intensity_0to1.csv", ["x", "y", "z", "intensity"], [x, y, z, inten / 255.0], f4 + ["%.4f"])
    note("edge/vlp16_frame_intensity_0to1.csv", "正常", n, "intensityが0〜1に正規化されている(対象外)。検知せず、丸めて0か1になる")
    bad = inten.copy()
    bad[::50] = 300.0
    bad[1::50] = -5.0
    write_csv(e / "vlp16_frame_intensity_out_of_range.csv", ["x", "y", "z", "intensity"], [x, y, z, bad], f4 + ["%d"])
    note("edge/vlp16_frame_intensity_out_of_range.csv", "正常", n, "intensityに300と-5が混じる → 255と0にクリップ")
    write_csv(e / "vlp16_frame_upper_case_columns.csv", ["X", "Y", "Z", "Intensity"], [x, y, z, inten], f4 + ["%d"])
    note("edge/vlp16_frame_upper_case_columns.csv", "エラー", n, "列名が大文字(X, Y, Z, Intensity)")
    write_csv(e / "vlp16_frame_utf8_bom.csv", ["x", "y", "z", "intensity"], [x, y, z, inten], f4 + ["%d"], bom=True)
    note("edge/vlp16_frame_utf8_bom.csv", "正常", n, "先頭にBOMがある(Excelで保存し直した場合) → 取り除いて読む")
    write_csv(e / "vlp16_frame_extra_columns_shuffled.csv", ["laser_id", "z", "intensity", "x", "note_id", "y"],
              [ring, z, inten, x, np.arange(n), y], ["%d", "%.4f", "%d", "%.4f", "%d", "%.4f"])
    note("edge/vlp16_frame_extra_columns_shuffled.csv", "正常", n, "列の順番が違い、余分な列がある")
    xn, yn, zn = x.copy(), y.copy(), z.copy()
    xn[::40], yn[5::40], zn[9::40] = np.nan, np.inf, np.nan
    write_csv(e / "vlp16_frame_nan_rows.csv", ["x", "y", "z", "intensity"], [xn, yn, zn, inten], f4 + ["%d"])
    note("edge/vlp16_frame_nan_rows.csv", "正常", n, "座標にNaNとinfが混じる行がある → その点を省く")
    xz, yz, zz = x.copy(), y.copy(), z.copy()
    xz[::30] = yz[::30] = zz[::30] = 0.0
    write_csv(e / "vlp16_frame_zero_points.csv", ["x", "y", "z", "intensity"], [xz, yz, zz, inten], f4 + ["%d"])
    note("edge/vlp16_frame_zero_points.csv", "正常", n, "(0, 0, 0)の点が混じる(反射なしを原点で表すドライバがある)")
    m0 = st["frame"] == 0
    order = np.argsort(VLP16_ELEV)
    r_o = np.where(st["valid"][m0], st["counts"][m0] * DIST_UNIT, np.nan)[:, order].T
    xo, yo, zo = to_xyz(r_o, st["az"][m0][:, order].T, st["el"][m0][:, order].T)
    io = np.where(np.isnan(r_o), np.nan, st["inten"][m0][:, order].T)
    write_pcd(e / "vlp16_organized_nan.pcd", ["x", "y", "z", "intensity"],
              [xo.ravel(), yo.ravel(), zo.ravel(), io.ravel()], True, width=r_o.shape[1], height=16)
    note("edge/vlp16_organized_nan.pcd", "正常", int(r_o.size),
         f"HEIGHT 16 × WIDTH {r_o.shape[1]} の格子状PCD。反射なしはNaN")
    (e / "header_only.csv").write_text("x,y,z,intensity\n")
    note("edge/header_only.csv", "エラー", 0, "見出しだけで点が0個")
    (e / "single_point.csv").write_text("x,y,z,intensity\n1.0,2.0,-0.5,40\n")
    note("edge/single_point.csv", "正常", 1, "点が1個")
    two = [p for p in payloads[:int(np.ceil(2 * 360 / AZ_PER_SEQ / 24))]]
    mixed = []
    for i, p in enumerate(two):
        mixed.append((i * pk_dt, 2368, p))
        if i % 15 == 0:
            mixed.append((i * pk_dt + 1e-4, 8308, bytes(512)))
    write_pcap(e / "vlp16_2frames_with_position_packets.pcap", mixed)
    note("edge/vlp16_2frames_with_position_packets.pcap", "正常", None,
         "データパケットの間にポート8308の512バイトのパケット(中身は0)が挟まる。読み飛ばすこと")

    # --- invalid
    v = out / "invalid"
    (v / "zero_byte.csv").write_bytes(b"")
    note("invalid/zero_byte.csv", "エラー", None, "0バイト")
    write_csv(v / "bad_columns.csv", ["px", "py", "pz", "refl"], [x[:200], y[:200], z[:200], inten[:200]], f4 + ["%d"])
    note("invalid/bad_columns.csv", "エラー", None, "列名が x/Points_0 などのどれでもない")
    write_csv(v / "missing_z.csv", ["x", "y", "intensity"], [x[:200], y[:200], inten[:200]], ["%.4f", "%.4f", "%d"])
    note("invalid/missing_z.csv", "エラー", None, "z列がない")
    (v / "not_numeric.csv").write_text("x,y,z,intensity\n1.0,2.0,abc,10\nfoo,2.0,3.0,20\n1.5,,3.0,30\n")
    note("invalid/not_numeric.csv", "エラー", None, "数値でないセルと空のセルがある")
    (v / "plain_text.csv").write_text("This is not a point cloud.\nJust two lines of text.\n")
    note("invalid/plain_text.csv", "エラー", None, "ただの文章")
    good = (out / "valid/vlp16_frame_xyzi_binary.pcd").read_bytes()
    (v / "truncated_binary.pcd").write_bytes(good[:len(good) // 2 + 3])
    note("invalid/truncated_binary.pcd", "エラー", None, "POINTSの数に対してデータが途中で切れている")
    (v / "bad_header.pcd").write_bytes(good.replace(b"FIELDS x y z intensity", b"FIELDS x y", 1))
    note("invalid/bad_header.pcd", "エラー", None, "FIELDSとSIZE/TYPE/COUNTの個数が合わない")
    goodply = (out / "valid/vlp16_frame_xyzi_binary.ply").read_bytes()
    (v / "truncated_binary.ply").write_bytes(goodply[:len(goodply) // 3 + 1])
    note("invalid/truncated_binary.ply", "エラー", None, "element vertex の数に対してデータが途中で切れている")
    (v / "csv_content_wrong_extension.pcd").write_bytes((out / "valid/vlp16_frame_xyzi.csv").read_bytes()[:4000])
    note("invalid/csv_content_wrong_extension.pcd", "エラー", None, "拡張子は.pcdだが中身はCSV")
    goodpcap = (out / "valid/vlp16_stream.pcap").read_bytes()
    (v / "truncated.pcap").write_bytes(goodpcap[:24 + 1264 * 100 + 500])
    note("invalid/truncated.pcap", "エラー", None, "100パケットのあと、パケットの途中で切れている → 読み込みを取り消す")
    write_pcap(v / "not_velodyne.pcap", [(i * 0.01, 5000, rng.bytes(300)) for i in range(20)])
    note("invalid/not_velodyne.pcap", "エラー", None, "Velodyneのデータパケットを1つも含まないpcap")

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "expected", "points", "note"])
        for rel, expect, npts, text in rows:
            w.writerow([rel, expect, "" if npts is None else npts, text])

    # --- read back
    ok = True
    az_b, counts_b, inten_b = read_vlp16_pcap(out / "valid/vlp16_stream.pcap")
    same = (np.array_equal(counts_b, st["counts"]) and np.array_equal(inten_b, st["inten"])
            and np.array_equal(az_b, np.rint(st["az"][::2, 0] * 100).astype(int) % 36000))
    print(f"pcap: {len(payloads)} packets, {int(st['valid'].sum())} returns, read back identical: {same}")
    ok &= same
    ref = np.column_stack([x, y, z, inten])
    for name in ("vlp16_frame_xyzi_ascii.pcd", "vlp16_frame_xyzi_binary.pcd",
                 "vlp16_frame_xyzi_ascii.ply", "vlp16_frame_xyzi_binary.ply"):
        got = read_pcd_or_ply(out / "valid" / name)
        good_ = got.shape == ref.shape and np.allclose(got, ref, atol=1e-3)
        print(f"{name}: {got.shape[0]} points, matches: {good_}")
        ok &= good_
    got = np.loadtxt(out / "valid/vlp16_frame_xyzi.csv", delimiter=",", skiprows=1)
    good_ = got.shape == ref.shape and np.allclose(got, ref, atol=1e-3)
    print(f"vlp16_frame_xyzi.csv: {got.shape[0]} points, matches: {good_}")
    ok &= good_
    print(f"frame 0: {n} points, range {r.min():.2f}-{r.max():.2f} m, "
          f"intensity 255 on {int((inten == 255).sum())} points; "
          f"vlp32c_like: {int(v32.sum())} points; files: {len(rows)}; all checks passed: {bool(ok)}")


if __name__ == "__main__":
    main()

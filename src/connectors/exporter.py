"""Exporter: point cloud, labels and intensity -> files.

Frames:  .csv / .pcd / .ply with a per-point label; optional label image (PNG).
Streams: same format as the input (.pcap rewritten in place, rosbag via rosbags).
"""
from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path

import numpy as np


class ExportError(Exception):
    pass


def assemble(frame, result):
    """Points, intensity and labels to show or write.

    Rewritten points get intensity 255; the others keep the input value.
    With result None the input frame is returned as it is (format conversion).
    """
    if result is None:
        return frame.xyz, frame.intensity, np.zeros(len(frame.xyz), np.uint8)
    inten = None
    if frame.intensity is not None:
        inten = np.full(len(result.xyz), 255, np.uint8)
        kept = result.src >= 0
        inten[kept] = frame.intensity[result.src[kept]]
    return result.xyz, inten, result.label


def make_export_dir(parent, kind, now=None):
    """Create '<kind>_<yyyymmdd>_<hhmmss>' (local time) under parent."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    out = Path(parent) / f"{kind}_{stamp}"
    k = 2
    while out.exists():
        out = Path(parent) / f"{kind}_{stamp}_{k}"
        k += 1
    out.mkdir(parents=True)
    return out


# ------------------------------------------------------------ frame files --
def write_csv(path, xyz, intensity, label):
    cols, names, fmts = [xyz[:, 0], xyz[:, 1], xyz[:, 2]], ["x", "y", "z"], ["%.4f"] * 3
    if intensity is not None:
        cols.append(intensity); names.append("intensity"); fmts.append("%d")
    if label is not None:
        cols.append(label); names.append("label"); fmts.append("%d")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(",".join(names) + "\n")
        np.savetxt(fh, np.column_stack(cols), delimiter=",", fmt=fmts)


def _table(xyz, intensity, label):
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if intensity is not None:
        fields.append(("intensity", "<f4"))
    if label is not None:
        fields.append(("label", "u1"))
    arr = np.zeros(len(xyz), np.dtype(fields))
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if intensity is not None:
        arr["intensity"] = intensity
    if label is not None:
        arr["label"] = label
    return arr


def write_pcd(path, xyz, intensity, label):
    arr = _table(xyz, intensity, label)
    names = arr.dtype.names
    kinds = ["U" if arr.dtype[n].kind == "u" else "F" for n in names]
    sizes = [str(arr.dtype[n].itemsize) for n in names]
    head = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            f"FIELDS {' '.join(names)}\nSIZE {' '.join(sizes)}\nTYPE {' '.join(kinds)}\n"
            f"COUNT {' '.join(['1'] * len(names))}\nWIDTH {len(arr)}\nHEIGHT 1\n"
            f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(arr)}\nDATA binary\n")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(arr.tobytes())


def write_ply(path, xyz, intensity, label):
    arr = _table(xyz, intensity, label)
    props = "".join(f"property {'uchar' if arr.dtype[n].kind == 'u' else 'float'} {n}\n" for n in arr.dtype.names)
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(arr)}\n{props}end_header\n"
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(arr.tobytes())


WRITERS = {"csv": write_csv, "pcd": write_pcd, "ply": write_ply}


def write_label_png(path, label_image):
    """8-bit PNG, pixel values 0 / 1 / 2. The top row is the highest laser."""
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(label_image[::-1]).astype(np.uint8), mode="L").save(path)


def export_frames(session, frames, fmt, parent, simulate=True, with_label=True, with_label_image=False, progress=None):
    """One file per frame: '<stem>_<frame:06d>.<ext>' (+ '_label.png')."""
    if fmt not in WRITERS:
        raise ExportError(f"Unknown format '{fmt}'.")
    out = make_export_dir(parent, "frames")
    stem = session.source.stem
    for k, f in enumerate(frames):
        frame, _ = session.frame(f)
        result = session.run(f) if simulate else None
        xyz, inten, label = assemble(frame, result)
        WRITERS[fmt](out / f"{stem}_{f:06d}.{fmt}", xyz, inten, label if with_label else None)
        if with_label_image and result is not None:
            write_label_png(out / f"{stem}_{f:06d}_label.png", result.label_image)
        if progress and progress(k + 1, len(frames)) is False:
            break
    return out


# ---------------------------------------------------------------- streams --
def patch_pcap_frame(arr, frame, ri, result, sensor):
    """Overwrite distance and intensity of the firings of one frame in the copy of the capture."""
    raw = frame.raw
    off, row, col = raw["offset"], raw["row"], raw["col"]
    n = len(off)
    pidx = np.full(n, -1, np.int64)
    pidx[raw["fir_of_point"]] = np.arange(len(raw["fir_of_point"]))
    L = result.label_image[row, col]
    S = ri.src[row, col]
    is_src = (pidx >= 0) & (pidx == S)
    chosen = is_src & (L == 2)
    free = np.nonzero((L == 2) & (S < 0))[0]                      # noise in a pixel that had no point
    if len(free):
        _, first = np.unique(row[free].astype(np.int64) * sensor.W + col[free], return_index=True)
        chosen[free[first]] = True
    counts = np.zeros(n, np.int64)
    inten = np.zeros(n, np.uint8)
    keep = is_src & (L == 0)
    counts[keep] = arr[off[keep]].astype(np.int64) | (arr[off[keep] + 1].astype(np.int64) << 8)
    inten[keep] = arr[off[keep] + 2]
    counts[chosen] = np.clip(np.rint(result.r_out[row[chosen], col[chosen]] / sensor.distance_unit_m), 1, 65535)
    inten[chosen] = 255
    arr[off] = counts & 0xFF
    arr[off + 1] = counts >> 8
    arr[off + 2] = inten


def export_pcap_stream(session, frames, parent, simulate=True, progress=None):
    src = session.source
    out = make_export_dir(parent, "stream")
    arr = np.array(src.arr)                                       # writable copy of the capture
    frames = list(frames)
    for k, f in enumerate(frames):
        if simulate:
            frame, ri = session.frame(f)
            patch_pcap_frame(arr, frame, ri, session.run(f), session.sensor)
        if progress and progress(k + 1, len(frames)) is False:
            break
    sel = np.nonzero((src.frame_of_blk >= frames[0]) & (src.frame_of_blk <= frames[-1]))[0]
    pk = src.pkt_of_blk[sel]
    lo, hi = src.recs[src.rec_of_pkt[pk.min()]], src.recs[src.rec_of_pkt[pk.max()]]
    path = out / f"{src.stem}.pcap"
    with open(path, "wb") as fh:
        fh.write(src.buf[:24])
        fh.write(arr[lo[0]:hi[0] + hi[1]].tobytes())
    return out


def export_rosbag_stream(session, frames, parent, simulate=True, progress=None):
    """Write the point-cloud topic of the selected frames to a new bag of the same kind.

    Only the point-cloud topic is written. Not yet run against real bags.
    """
    src = session.source
    try:
        from rosbags.rosbag1 import Writer as Writer1
        from rosbags.rosbag2 import Writer as Writer2
    except ImportError as exc:
        raise ExportError("Writing rosbag files needs the 'rosbags' package (pip install rosbags).") from exc
    out = make_export_dir(parent, "stream")
    ros1 = src.fmt == "rosbag1"
    target = out / (f"{src.stem}.bag" if ros1 else src.stem)
    ts = src.typestore
    writer = Writer1(target) if ros1 else Writer2(target, version=Writer2.VERSION_LATEST)
    frames = list(frames)
    try:
        with writer:
            conn = writer.add_connection(src.topic, src.msgtype, typestore=ts)
            for k, f in enumerate(frames):
                t, msg = src.message(f)
                if simulate:
                    from .loader import pointcloud2_dtype
                    frame, _ = session.frame(f)
                    result = session.run(f)
                    dt = pointcloud2_dtype(msg)
                    old = np.frombuffer(bytes(msg.data), dt, count=msg.width * msg.height)
                    xyz, inten, _ = assemble(frame, result)
                    new = np.zeros(len(xyz), dt)
                    kept = result.src >= 0
                    new[kept] = old[frame.raw["kept"][result.src[kept]]]     # unchanged points keep every field
                    for i, c in enumerate("xyz"):
                        new[c][~kept] = xyz[~kept, i]
                    if "intensity" in dt.names:
                        new["intensity"][~kept] = 255
                    msg = dataclasses.replace(msg, height=1, width=len(new), row_step=len(new) * msg.point_step,
                                              data=np.frombuffer(new.tobytes(), np.uint8), is_dense=True)
                raw = ts.serialize_ros1(msg, src.msgtype) if ros1 else ts.serialize_cdr(msg, src.msgtype)
                writer.write(conn, t, raw)
                if progress and progress(k + 1, len(frames)) is False:
                    break
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"Cannot write the rosbag: {exc}") from exc
    return out


def export_stream(session, frames, parent, simulate=True, progress=None):
    fmt = session.source.fmt
    if fmt == "pcap":
        return export_pcap_stream(session, frames, parent, simulate, progress)
    if fmt in ("rosbag1", "rosbag2"):
        return export_rosbag_stream(session, frames, parent, simulate, progress)
    raise ExportError("Stream export is only available for .pcap and rosbag input.")

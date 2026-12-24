# LiDAR Random Noise Attack Simulator

A GUI application that applies a random-noise (HFR) attack model to LiDAR point clouds
of Velodyne VLP-16 / VLP-32C and writes the attacked point clouds with ground-truth labels.

## Install and run

```
pip install -r requirements.txt
python main.py                 # or: python main.py path/to/file
```

Python 3.10 or later. The 3D viewer needs PyOpenGL; without it only the 2D view is available.

## Layout

```
configs/
  app-settings.yaml            seed, rosbag topic, view settings
  sensors/                     hardware specifications (one file per LiDAR model)
  attack_model/                presets: measured model values and default attack conditions
src/
  config.py                    reading and writing the configuration files
  session.py                   loaded file, selected models, conditions, results
  connectors/loader.py         files -> point cloud and range image
  connectors/exporter.py       point cloud and labels -> files
  sim_engine/sim_engine.py     attack model
  ui/userinterface.py          GUI
tests/                         pytest tests and synthetic test data
tools/make_testdata.py         generates tests/data
docs/design.md                 specification (Japanese)
```

## Input and output

| Input | Kind | Stream export | Frame export |
|---|---|---|---|
| .pcap (Velodyne data packets, single return) | stream | .pcap | .csv / .pcd / .ply |
| rosbag, ROS 1 and ROS 2 sqlite3 (sensor_msgs/PointCloud2) | stream | same kind of bag | .csv / .pcd / .ply |
| .csv / .pcd / .ply | one frame | - | .csv / .pcd / .ply |

- CSV columns (case-sensitive): `x, y, z` or `Points_0, Points_1, Points_2`; optional `intensity` (0-255).
- Every export creates a new folder `frames_<yyyymmdd>_<hhmmss>` or `stream_<yyyymmdd>_<hhmmss>`.
- Frame files are named `<input name>_<frame, 6 digits>.<ext>`; label images `..._label.png`.
- Labels: 0 unchanged, 1 removed, 2 noise. Per-point labels hold 0 and 2 (removed points no longer exist);
  the label image (optional) holds all three. Its top row is the highest laser.
- Rewritten points get intensity 255. Use the label, not the intensity, to tell them apart.

## Status

Tested here (`pytest -q`, 41 tests): loading rules, range image, attack model, frame export, pcap stream export.

Not yet run:

- the GUI (`src/ui/userinterface.py`) - written without PySide6 / pyqtgraph available;
- rosbag reading and writing - written against the rosbags documentation, no bag was available;
- the synthetic pcap has not been opened in VeloView or another tool.

To check before use:

- `configs/sensors/vlp32.yaml`: the elevation and azimuth-offset tables were typed from memory;
- `min_range_m` and `range_sigma_m` in both sensor files;
- `pulse_range_m` in the presets and the rule that picks the line of a rewritten ray (see docs/design.md, section 11).

## Citation
```
@misc{nagata2026opensourcesimulatorrandomnoise,
      title={An Open-Source Simulator of Random Noise Attacks on Velodyne VLP-16 and VLP-32C LiDARs}, 
      author={Rokuto Nagata},
      year={2026},
      eprint={2612.33147},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.33147}, 
}
```

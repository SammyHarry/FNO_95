import os
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

project = Path(__file__).resolve().parent.parent
data = Path(os.environ.get("TRAFFICCHECK_DATA_DIR", project / "data")).expanduser().resolve()
capture_id = "20261015T180649Z"
results = project / "reruns" / capture_id / "homography"
capture = data / "capture"
frame_index = 3518
frames = pd.read_csv(data / "tracking" / "camera_4363_frame_detections.csv").set_index("frame_index")
frame = frames.loc[frame_index]
manifest = pd.read_csv(capture / f"camera_4363_segment_manifest_{capture_id}.csv").set_index("segment_number")
segment = manifest.loc[frame.segment_number]
offset = pd.Timestamp(frame.time_utc_estimated) - pd.Timestamp(segment.start_utc)
local_index = round(offset.total_seconds() * frame.fps)
t = (pd.Timestamp(frame.time_utc_estimated) - pd.Timestamp(frames.time_utc_estimated.iloc[0])).total_seconds()
reader = imageio_ffmpeg.read_frames(str(capture / f"camera_4363_raw_segments_{capture_id}" / segment.file), pix_fmt="rgb24")
try:
    meta = next(reader)
    assert meta["fps"] == frame.fps
    raw = next(data for i, data in enumerate(reader) if i == local_index)
finally:
    reader.close()
w, h = meta["size"]
rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
tracks = pd.read_csv(results / "camera_4363_mapped_detections.csv")
chosen = tracks.loc[tracks.frame_index.eq(frame_index)].sort_values("forward_ft")
assert chosen.track_id.tolist() == [2073, 2071]
rho = pd.read_csv(results / "camera_4363_forward_distance_kymograph.csv",
                  usecols=["forward_ft", "elapsed_seconds", "density_vehicles_per_mile_per_lane"])
short = rho[rho.elapsed_seconds.between(233.9, 236.15)].pivot(
    index="forward_ft", columns="elapsed_seconds", values="density_vehicles_per_mile_per_lane")
assert np.min(abs(short.columns.to_numpy() - t)) < 1e-5
low, high = short.columns[[0, -1]]
half_frame = .5 / frame.fps

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#171717",
                     "text.color": "#171717", "axes.titlesize": 10})
fig = plt.figure(figsize=(7.2, 2.49), dpi=260)
left = fig.add_axes([0.005, 0.17, 0.345, 0.68])
right = fig.add_axes([0.444, 0.17, 0.408, 0.68])
colorbar = fig.add_axes([0.874, 0.17, 0.021, 0.68])
left.imshow(rgb, interpolation="nearest")
left.set_anchor("W")
left.set_axis_off()
left.set_title("Camera frame", loc="left", pad=10, fontweight="bold")
colors = ["#5ff2e5", "#ffcf55"]
for label, color, (_, car) in zip(("1", "2"), colors, chosen.iterrows()):
    left.add_patch(Rectangle((car.x1, car.y1), car.x2-car.x1, car.y2-car.y1,
                             linewidth=1.25, edgecolor=color, facecolor="none"))
    left.text(car.x1-1, car.y1-3, label, color="#101820", fontsize=8, weight="bold",
              bbox={"facecolor": color, "edgecolor":"none","pad":1.3}, ha="right")

im = right.imshow(short.to_numpy(), origin="lower", aspect="auto", cmap="magma",
                  interpolation="nearest", vmin=0, vmax=150,
                  extent=(low-half_frame, high+half_frame, 0, 90))
right.set_title("Processed density", loc="left", pad=10, fontweight="bold")
right.axvline(t, color="white", lw=0.9, linestyle="--", alpha=0.9)
for color, (_, car) in zip(colors, chosen.iterrows()):
    right.scatter(t, car.forward_ft, facecolor="none", edgecolor=color, s=47, linewidth=1.4, zorder=5)
right.set_xticks([234, 234.5, 235, 235.5, 236])
right.set_yticks([0, 30, 60, 90])
right.set_xlabel("Time since capture began (s)")
right.set_ylabel("Road position (ft)", labelpad=2)
cb = fig.colorbar(im, cax=colorbar, ticks=[0, 50, 100, 150])
cb.ax.tick_params(labelsize=8, length=2)
cb.set_label("Vehicles / mile / lane", size=8, labelpad=4)
fig.savefig(project / "figures" / "Camera_4363_frame_and_density.png", dpi=300)
print(f"Frame {frame_index}, segment {frame.segment_number}, decoded frame {local_index}, {t:.2f} s. "
      f"Track positions: {chosen.forward_ft.round(1).tolist()}. Density max within view: {short.max().max():.1f}.")

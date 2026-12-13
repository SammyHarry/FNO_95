"""Select image points and enter their known road-plane coordinates."""
from pathlib import Path
import os
import csv

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image as PILImage

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("TRAFFICCHECK_DATA_DIR", PROJECT_DIR / "data")).expanduser().resolve()
DATA_DIR = DATA_ROOT / "capture"
SEGMENT_DIR = DATA_DIR / "camera_4363_raw_segments_20261015T180649Z"
MANIFEST_PATH = DATA_DIR / "camera_4363_segment_manifest_20261015T180649Z.csv"
OUTPUT_DIR = PROJECT_DIR / "reruns" / "calibration"
POINTS_PATH = OUTPUT_DIR / "camera_4363_calibration_points.csv"
PREVIEW_PATH = OUTPUT_DIR / "camera_4363_calibration_points_preview.png"
CAMERA_ID = "4363"
CROP_LINES = (0.20, 0.45, 0.50, 0.25)
CALIBRATION_SEGMENT_INDEX = 300


def crop_below_lines(frame_rgb):
    height, width = frame_rgb.shape[:2]
    left_1, right_1, left_2, right_2 = CROP_LINES
    x_fraction = np.linspace(0, 1, width)
    line_1 = left_1 + (right_1 - left_1) * x_fraction
    line_2 = left_2 + (right_2 - left_2) * x_fraction
    cutoff_y = np.maximum(line_1, line_2) * (height - 1)
    keep = np.arange(height)[:, None] >= cutoff_y[None, :]
    cropped = frame_rgb.copy()
    cropped[~keep] = 0
    return cropped


def first_frame(segment_path):
    reader = imageio_ffmpeg.read_frames(str(segment_path), pix_fmt="rgb24")
    try:
        info = next(reader)
        width, height = info["size"]
        raw = next(reader)
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    finally:
        reader.close()


def choose_image_points(image):
    points = []
    labels = []
    figure, axis = plt.subplots(figsize=(12, 8))
    axis.imshow(image)
    axis.set_title(
        "Click road-marking points in order. Enter = finish; Backspace = undo; q = finish"
    )
    axis.set_xlabel("Image x (pixels)")
    axis.set_ylabel("Image y (pixels)")
    height, width = image.shape[:2]
    axis.set_xticks(np.arange(0, width, 10), minor=True)
    axis.set_yticks(np.arange(0, height, 10), minor=True)
    axis.set_xticks(np.arange(0, width, 20))
    axis.set_yticks(np.arange(0, height, 20))
    axis.grid(which="major", color="yellow", alpha=0.35)
    axis.grid(which="minor", color="white", alpha=0.15, linestyle=":")

    def on_click(event):
        if event.inaxes != axis or event.xdata is None or event.ydata is None:
            return
        point = (float(event.xdata), float(event.ydata))
        points.append(point)
        number = len(points)
        axis.scatter([point[0]], [point[1]], s=90, c="#00ff66", edgecolors="black", zorder=5)
        label = axis.annotate(
            str(number), point, xytext=(6, -8), textcoords="offset points",
            color="white", weight="bold",
            bbox={"boxstyle": "circle,pad=0.25", "fc": "#d62728", "ec": "white"},
            zorder=6,
        )
        labels.append(label)
        figure.canvas.draw_idle()
        print(f"Selected point {number}: pixel x={point[0]:.1f}, y={point[1]:.1f}")

    def on_key(event):
        if event.key in ("enter", "q"):
            plt.close(figure)
        elif event.key == "backspace" and points:
            points.pop()
            labels.pop().remove()
            axis.clear()
            axis.imshow(image)
            axis.set_title("Click road-marking points in order. Enter = finish; Backspace = undo; q = finish")
            axis.set_xlabel("Image x (pixels)")
            axis.set_ylabel("Image y (pixels)")
            axis.set_xticks(np.arange(0, width, 10), minor=True)
            axis.set_yticks(np.arange(0, height, 10), minor=True)
            axis.set_xticks(np.arange(0, width, 20))
            axis.set_yticks(np.arange(0, height, 20))
            axis.grid(which="major", color="yellow", alpha=0.35)
            axis.grid(which="minor", color="white", alpha=0.15, linestyle=":")
            for i, (x, y) in enumerate(points, 1):
                axis.scatter([x], [y], s=90, c="#00ff66", edgecolors="black", zorder=5)
                label = axis.annotate(
                    str(i), (x, y), xytext=(6, -8), textcoords="offset points",
                    color="white", weight="bold",
                    bbox={"boxstyle": "circle,pad=0.25", "fc": "#d62728", "ec": "white"},
                    zorder=6,
                )
                labels[i - 1] = label
            figure.canvas.draw_idle()

    figure.canvas.mpl_connect("button_press_event", on_click)
    figure.canvas.mpl_connect("key_press_event", on_key)
    plt.tight_layout()
    plt.show()
    return points


def read_coordinate(prompt):
    while True:
        value = input(prompt).strip()
        try:
            number = float(value)
            if not np.isfinite(number):
                raise ValueError
            return number
        except ValueError:
            print("Enter a finite number, for example 12 or 40.")


def render_saved_preview(frame, image_array, road_array):
    figure = plt.figure(figsize=(15, 8))
    grid = figure.add_gridspec(1, 2, width_ratios=[3, 2])
    axis = figure.add_subplot(grid[0, 0])
    table_axis = figure.add_subplot(grid[0, 1])
    axis.imshow(frame)
    offsets = [(-13, -12), (10, -12), (-13, 12), (10, 12)]
    for i, ((x, y), (lateral, forward)) in enumerate(zip(image_array, road_array), 1):
        axis.scatter(x, y, s=45, c="#00ff66", edgecolors="black", zorder=5)
        dx, dy = offsets[(i - 1) % len(offsets)]
        axis.annotate(
            str(i), (x, y), xytext=(dx, dy), textcoords="offset points",
            color="white", fontsize=8, weight="bold",
            bbox={"boxstyle": "circle,pad=0.22", "fc": "#d62728", "ec": "white"},
            arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.7},
            zorder=6,
        )
    axis.set_title("Selected image points")
    axis.set_xlabel("Image x (pixels)")
    axis.set_ylabel("Image y (pixels)")
    axis.grid(color="yellow", alpha=0.25)

    table_axis.axis("off")
    rows = [
        [f"{i}", f"{x:.1f}", f"{y:.1f}", f"{lateral:g}", f"{forward:g}"]
        for i, ((x, y), (lateral, forward)) in enumerate(zip(image_array, road_array), 1)
    ]
    table = table_axis.table(
        cellText=rows,
        colLabels=["ID", "pixel x", "pixel y", "lateral ft", "forward ft"],
        cellLoc="center", loc="center", colWidths=[0.12, 0.18, 0.18, 0.22, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.55)
    table_axis.set_title("Road coordinates assigned to each click", pad=18)
    figure.suptitle("Camera 4363 calibration points", fontsize=15)
    figure.tight_layout()
    figure.savefig(PREVIEW_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved numbered preview: {PREVIEW_PATH}")
    plt.show()


def main():
    if not MANIFEST_PATH.exists() or not SEGMENT_DIR.exists():
        raise FileNotFoundError(f"Camera 4363 capture files were not found under {DATA_DIR}")

    if POINTS_PATH.exists():
        answer = input(f"{POINTS_PATH.name} already exists. Replace it? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Kept the existing calibration points; nothing was changed.")
            return

    manifest = pd.read_csv(MANIFEST_PATH)
    manifest["start_utc"] = pd.to_datetime(manifest["start_utc"], utc=True)
    manifest = manifest.sort_values("segment_number").reset_index(drop=True)
    index = min(CALIBRATION_SEGMENT_INDEX, len(manifest) - 1)
    row = manifest.iloc[index]
    frame = crop_below_lines(first_frame(SEGMENT_DIR / row["file"]))

    print(f"Camera {CAMERA_ID}; calibration frame UTC: {row.start_utc}")
    print("Click matching lane-marking locations in the image, then press Enter in the image window.")
    print("Choose points across the road and along its length; do not use only one straight line.")
    image_points = choose_image_points(frame)
    if len(image_points) < 4:
        raise ValueError(f"Select at least 4 points; you selected {len(image_points)}.")

    road_points = []
    print("\nNow enter each clicked point's known road-plane coordinates in feet.")
    print("Use the same order as the numbered image points; forward_ft should increase with NB traffic.")
    for number, (x, y) in enumerate(image_points, 1):
        print(f"Point {number}: image x={x:.1f}, y={y:.1f}")
        lateral = read_coordinate("  lateral_ft: ")
        forward = read_coordinate("  forward_ft: ")
        road_points.append((lateral, forward))

    image_array = np.asarray(image_points, dtype=np.float32)
    road_array = np.asarray(road_points, dtype=np.float32)
    if np.linalg.matrix_rank(image_array - image_array.mean(axis=0)) < 2:
        raise ValueError("Selected image points lie on one line. Select points across the road as well.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with POINTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["point_id", "image_x", "image_y", "lateral_ft", "forward_ft"])
        for i, ((x, y), (lateral, forward)) in enumerate(zip(image_array, road_array), 1):
            writer.writerow([i, f"{x:.3f}", f"{y:.3f}", f"{lateral:.3f}", f"{forward:.3f}"])

    render_saved_preview(frame, image_array, road_array)
    print(f"Saved point data: {POINTS_PATH}")


if __name__ == "__main__":
    main()

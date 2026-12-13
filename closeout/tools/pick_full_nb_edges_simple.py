"""Select outer NB through-lane edges without manually entering road feet."""
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pick_homography_points as picker

OUTPUT_DIR = picker.OUTPUT_DIR
BASE_POINTS_PATH = picker.PROJECT_DIR / "calibration" / "camera_4363_calibration_points.csv"
FULL_POINTS_PATH = OUTPUT_DIR / "camera_4363_full_nb_calibration_points.csv"
FULL_PREVIEW_PATH = OUTPUT_DIR / "camera_4363_full_nb_calibration_points_preview.png"
LEFT_EDGE_FT = -12.0
RIGHT_EDGE_FT = 24.0
POINTS_PER_EDGE = 6


def choose_six(image, title, existing_points):
    points, artists = [], []
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)
    ax.scatter(existing_points[:, 0], existing_points[:, 1], s=55,
               c="#00c8ff", edgecolors="black", label="Existing calibration")
    for i, (x, y) in enumerate(existing_points, 1):
        ax.annotate(f"B{i}", (x, y), xytext=(5, -7), textcoords="offset points",
                    color="white", fontsize=8,
                    bbox={"boxstyle": "round,pad=.2", "fc": "#087ea4", "ec": "white"})
    ax.set_title(title + "\nClick 6 points; Enter finishes; Backspace undoes")
    ax.set_xlabel("Image x (pixels)")
    ax.set_ylabel("Image y (pixels)")
    ax.grid(color="yellow", alpha=.25)

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        points.append((x, y))
        dot = ax.scatter([x], [y], s=80, c="#ff3b30", edgecolors="white", zorder=5)
        label = ax.annotate(str(len(points)), (x, y), xytext=(5, -7), textcoords="offset points",
                            color="white", weight="bold",
                            bbox={"boxstyle": "circle,pad=.2", "fc": "#d62728", "ec": "white"}, zorder=6)
        artists.extend([dot, label])
        fig.canvas.draw_idle()
        print(f"Selected {len(points)}/{POINTS_PER_EDGE}: pixel ({x:.1f}, {y:.1f})")

    def on_key(event):
        if event.key in ("enter", "q"):
            if len(points) == POINTS_PER_EDGE:
                plt.close(fig)
            else:
                print(f"Select {POINTS_PER_EDGE - len(points)} more points, or press Ctrl+C to cancel.")
        elif event.key == "backspace" and points:
            points.pop()
            artists[-2].remove()
            artists[-1].remove()
            del artists[-2:]
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.tight_layout()
    plt.show()
    return points


def main():
    if not BASE_POINTS_PATH.exists():
        raise FileNotFoundError(f"Original calibration points not found: {BASE_POINTS_PATH}")
    if not picker.MANIFEST_PATH.exists() or not picker.SEGMENT_DIR.exists():
        raise FileNotFoundError(f"Camera capture files not found under {picker.DATA_DIR}")
    if FULL_POINTS_PATH.exists():
        answer = input(f"{FULL_POINTS_PATH.name} exists. Replace it? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Kept the existing expanded calibration.")
            return

    base = pd.read_csv(BASE_POINTS_PATH)
    image_base = base[["image_x", "image_y"]].to_numpy(dtype=np.float32)
    road_base = base[["lateral_ft", "forward_ft"]].to_numpy(dtype=np.float32)
    base_h, _ = cv2.findHomography(image_base, road_base, cv2.RANSAC, 2.0)
    if base_h is None:
        raise RuntimeError("Could not load the existing homography.")

    manifest = pd.read_csv(picker.MANIFEST_PATH)
    manifest["start_utc"] = pd.to_datetime(manifest["start_utc"], utc=True)
    manifest = manifest.sort_values("segment_number").reset_index(drop=True)
    row = manifest.iloc[min(picker.CALIBRATION_SEGMENT_INDEX, len(manifest) - 1)]
    frame = picker.crop_below_lines(picker.first_frame(picker.SEGMENT_DIR / row["file"]))

    print("No foot measurements are needed for clicking.")
    print("The existing calibration supplies forward position and the working 12 ft lane-width scale.")
    print("Select ONLY the three NB through lanes; leave the exit lane out.")
    print("First, click 6 points on the left boundary of the leftmost through lane.")
    print("That is the lane divider immediately to the RIGHT of the exit lane—not the solid shoulder edge.")
    left_pixels = choose_six(
        frame,
        "LEFT EDGE — leftmost NB through lane (exclude exit; do not select shoulder)",
        image_base,
    )
    print("Now click 6 points on the right boundary of the rightmost NB through lane.")
    right_pixels = choose_six(
        frame,
        "RIGHT EDGE — rightmost NB through lane (exclude shoulder beyond the road)",
        image_base,
    )

    added_pixels = np.asarray(left_pixels + right_pixels, dtype=np.float32)
    base_coordinates = cv2.perspectiveTransform(added_pixels.reshape(-1, 1, 2), base_h).reshape(-1, 2)
    # Existing 0–12 ft calibration is retained. Neighboring lane edges use the
    # same 12 ft width assumption; forward coordinates inherit its established scale.
    added_road = np.column_stack([
        np.r_[np.full(POINTS_PER_EDGE, LEFT_EDGE_FT), np.full(POINTS_PER_EDGE, RIGHT_EDGE_FT)],
        base_coordinates[:, 1],
    ])
    min_forward, max_forward = road_base[:, 1].min(), road_base[:, 1].max()
    outside = (added_road[:, 1] < min_forward - 5) | (added_road[:, 1] > max_forward + 5)
    if outside.any():
        bad = np.where(outside)[0] + 1
        raise ValueError(
            f"Points {bad.tolist()} fall outside the calibrated forward span. "
            "Reopen and choose edge points within the same visible road length as the blue base points."
        )

    added = pd.DataFrame(added_pixels, columns=["image_x", "image_y"])
    added["lateral_ft"] = added_road[:, 0]
    added["forward_ft"] = added_road[:, 1]
    full = pd.concat([base, added], ignore_index=True)
    full.insert(0, "point_id", np.arange(1, len(full) + 1))
    full = full[["point_id", "image_x", "image_y", "lateral_ft", "forward_ft"]]
    if np.linalg.matrix_rank(full[["image_x", "image_y"]].to_numpy() - full[["image_x", "image_y"]].to_numpy().mean(axis=0)) < 2:
        raise ValueError("Selected points do not span the image plane; recheck the lane edges.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_POINTS_PATH, index=False, float_format="%.3f")
    picker.PREVIEW_PATH = FULL_PREVIEW_PATH
    picker.render_saved_preview(frame, full[["image_x", "image_y"]].to_numpy(), full[["lateral_ft", "forward_ft"]].to_numpy())
    print(f"Saved expanded points: {FULL_POINTS_PATH}")
    print(f"Saved numbered preview: {FULL_PREVIEW_PATH}")
    print("Original one-lane calibration was left unchanged.")
    print("Outer lateral positions use the existing equal-12-ft-lane assumption.")
    print("Forward coordinates inherit the existing calibrated transform; they are not new independent distance measurements.")


if __name__ == "__main__":
    main()

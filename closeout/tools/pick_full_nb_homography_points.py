"""Extend Camera 4363's existing one-lane homography across the full NB road."""
import csv
import sys

import numpy as np
import pandas as pd

import pick_homography_points as picker

OUTPUT_DIR = picker.OUTPUT_DIR
BASE_POINTS_PATH = picker.PROJECT_DIR / "calibration" / "camera_4363_calibration_points.csv"
FULL_POINTS_PATH = OUTPUT_DIR / "camera_4363_full_nb_calibration_points.csv"
FULL_PREVIEW_PATH = OUTPUT_DIR / "camera_4363_full_nb_calibration_points_preview.png"

# The existing calibration spans lateral 0–12 ft. This extension assumes one
# additional NB lane lies on each side, with outer lane-divider stripes at -12 and 24 ft.
EXPECTED_ADDITIONAL_LANES_FT = (-12.0, 24.0)


def main():
    if not BASE_POINTS_PATH.exists():
        raise FileNotFoundError(f"Run the original calibration first: {BASE_POINTS_PATH}")
    if not picker.MANIFEST_PATH.exists() or not picker.SEGMENT_DIR.exists():
        raise FileNotFoundError(f"Camera 4363 capture files were not found under {picker.DATA_DIR}")

    if FULL_POINTS_PATH.exists():
        answer = input(f"{FULL_POINTS_PATH.name} already exists. Replace it? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Kept the existing full-NB points; nothing was changed.")
            return

    base = pd.read_csv(BASE_POINTS_PATH)
    base_min, base_max = base.lateral_ft.min(), base.lateral_ft.max()
    print(f"Loaded existing lane calibration: lateral {base_min:g}–{base_max:g} ft.")
    print("This extension assumes the added NB lane-divider stripes are at lateral -12 ft and 24 ft.")
    print("If that is not the correct side of the NB roadway in the preview, stop with Ctrl+C.")
    print("You will click 12 points: 6 on each of the next two lane-divider stripes.")
    print("Use ordinary dashed through-lane lines, not the shoulder, median, or opposing lanes.")
    print("For each stripe, click visible dash starts/ends along the road, spread across the view.")

    manifest = pd.read_csv(picker.MANIFEST_PATH)
    manifest["start_utc"] = pd.to_datetime(manifest["start_utc"], utc=True)
    manifest = manifest.sort_values("segment_number").reset_index(drop=True)
    index = min(picker.CALIBRATION_SEGMENT_INDEX, len(manifest) - 1)
    row = manifest.iloc[index]
    frame = picker.crop_below_lines(
        picker.first_frame(picker.SEGMENT_DIR / row["file"])
    )
    print(f"Calibration frame UTC: {row.start_utc}")
    print("Click the 12 extra points in order; press Enter when finished; Backspace undoes a click.")
    added_image_points = picker.choose_image_points(frame)
    if len(added_image_points) != 12:
        raise ValueError(f"Select exactly 12 additional points; you selected {len(added_image_points)}.")

    added_road_points = []
    print("\nEnter road coordinates in feet for each new click.")
    print("Use lateral_ft -12 for the left added stripe and 24 for the right added stripe.")
    print("Use the same forward_ft convention as the original points (increasing with NB traffic).")
    for number, (x, y) in enumerate(added_image_points, 1):
        print(f"Additional point {number}: image x={x:.1f}, y={y:.1f}")
        lateral = picker.read_coordinate("  lateral_ft (-12 or 24): ")
        forward = picker.read_coordinate("  forward_ft (match the dash position): ")
        if lateral not in EXPECTED_ADDITIONAL_LANES_FT:
            raise ValueError("Additional points must use lateral_ft -12 or 24 to extend the three-lane area.")
        added_road_points.append((lateral, forward))

    added = pd.DataFrame(added_image_points, columns=["image_x", "image_y"])
    added["lateral_ft"] = [point[0] for point in added_road_points]
    added["forward_ft"] = [point[1] for point in added_road_points]
    counts_per_added_stripe = added["lateral_ft"].value_counts().to_dict()
    if any(counts_per_added_stripe.get(lane_ft, 0) != 6 for lane_ft in EXPECTED_ADDITIONAL_LANES_FT):
        raise ValueError("Select exactly six points on each added stripe: six at lateral -12 ft and six at 24 ft.")
    if any(added.loc[added.lateral_ft == lane_ft, "forward_ft"].nunique() < 3
           for lane_ft in EXPECTED_ADDITIONAL_LANES_FT):
        raise ValueError("Spread each stripe's points across at least three forward positions.")
    full = pd.concat([base, added], ignore_index=True)
    full.insert(0, "point_id", np.arange(1, len(full) + 1))
    full = full[["point_id", "image_x", "image_y", "lateral_ft", "forward_ft"]]

    if full.lateral_ft.min() > -12 or full.lateral_ft.max() < 24:
        raise ValueError("The new points do not span the expected -12–24 ft width for three lanes.")
    image_array = full[["image_x", "image_y"]].to_numpy(dtype=np.float32)
    road_array = full[["lateral_ft", "forward_ft"]].to_numpy(dtype=np.float32)
    if np.linalg.matrix_rank(image_array - image_array.mean(axis=0)) < 2:
        raise ValueError("Selected image points are collinear; include points across lane stripes and road length.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_POINTS_PATH, index=False, float_format="%.3f")
    picker.PREVIEW_PATH = FULL_PREVIEW_PATH
    picker.render_saved_preview(frame, image_array, road_array)
    print(f"Saved full-NB calibration points: {FULL_POINTS_PATH}")
    print(f"Saved numbered preview: {FULL_PREVIEW_PATH}")
    print("Original one-lane calibration file was left unchanged.")


if __name__ == "__main__":
    main()

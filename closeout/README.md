# I-95 northbound at mile marker 130

The [DATA 390 research handoff](DATA_390_Research_Handoff.pdf) describes how we used Camera 4363 to estimate vehicle speeds and density. We tracked cars and trucks in the first 30 minutes of a 90-minute recording from October 15, 2026.

![Two tracked vehicles and their positions on the density plot at 234.53 seconds](figures/Camera_4363_frame_and_density.png)

## Results

- **Road position.** The [12 lane-marking points](figures/camera_4363_calibration_points_preview.png) span [one lane](figures/camera_4363_full_frame_birdseye.png). We extended the transform across [three through lanes](figures/camera_4363_mainline_no_exit_check.png) and used the [lateral distribution](figures/camera_4363_homography_lateral_distribution.png) to separate exit traffic. The [first 30 car paths](figures/camera_4363_first30_car_static_lane_paths.png) show the resulting tracks.
- **Speed.** Across [five matched five-minute intervals](tables/camera_4363_homography_sensor_speed_comparison.csv), the [camera median](figures/camera_4363_homography_sensor_speed.png) averaged 1.59 mph below the detector’s vehicle-weighted mean. Video times are estimated from segment timing.
- **Density.** The [30-minute plot](figures/camera_4363_forward_density_full_interval_sigma15ft.png) and [30-second detail](figures/camera_4363_forward_density_zoom_30s_sigma15ft.png) show the density of retained tracks. Each frame pools the three through lanes and uses a 15 ft Gaussian along the road. The 15-pixel movement requirement can exclude stopped vehicles.

## Reproduce the October analysis

Install packages from the repository root with `python -m pip install -r closeout/requirements.txt`. Set `TRAFFICCHECK_DATA_DIR` to the separately shared data directory containing `capture/` and `tracking/`. The videos, sensor polls, track tables and model weights stay outside Git.

1. Run [03_homography_density.ipynb](notebooks/03_homography_density.ipynb) with its defaults. It reads the saved tracks, segment manifest, video, detector polls and [calibration coordinates](calibration/camera_4363_calibration_points.csv). Results go to `closeout/reruns/20261015T180649Z/homography/`.
2. Run `python closeout/tools/make_frame_density_figure.py` from the repository root to reproduce the paired figure above.

To regenerate tracks, place `yolo11s.pt` under `model/` in the data directory and run [02_vehicle_tracking.ipynb](notebooks/02_vehicle_tracking.ipynb). Set `USE_SAVED_TRACKS = False` in 03 to analyze the new tables separately.

## Record another session

Set `VDOT_SENSOR_URL` in the notebook environment and run [01_data_collection.ipynb](notebooks/01_data_collection.ipynb). Use the printed capture ID in 02 and 03. Run them in order. Each recording has its own folder under `closeout/reruns/`.

Check that the crop and road markings still line up before using the October calibration. If the view changed, adjust the crop in both notebooks and use the [point picker](tools/pick_homography_points.py) with the new segment directory and manifest. Set `POINTS_PATH` in 03 to the resulting CSV.

## Next experiment

Align density and velocity fields from several I-95 cameras by UTC and highway distance. Keep unobserved stretches masked. Train a Fourier neural operator to forecast both fields and evaluate on a separate recording. Withholding an intermediate camera would let us test predictions across a gap.

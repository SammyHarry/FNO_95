# DATA 390 closeout

The [one-page summary](DATA_390_Pipeline_Summary.pdf) describes how VDOT Camera 4363 and the nearby northbound detector were used to estimate vehicle speeds and traffic density. The October 15, 2026 recording covers about 90 minutes. The analysis here uses the first 30 minutes of saved YOLO and ByteTrack detections.

The main difficulties were detecting vehicles reliably with YOLO, following them across frames with ByteTrack, and reducing an angled view of three lanes to a single distance axis along the highway. The sensor comparison checks aggregate speed. It cannot measure how many vehicles YOLO missed.

The [research handoff](DATA_390_Research_Handoff.pdf) adds the speed and density calculations, calibration checks for each camera, and two research objectives.

1. Build a mesoscopic view of I-95 northbound by aligning density and velocity fields from multiple cameras by time and road position. Miles of road can fall between views, so a slowdown may go unseen. Keep these gaps unobserved and test predictions by withholding an intermediate camera’s measurements.
2. Train a Fourier neural operator (FNO) to forecast how both fields evolve. On a separate recording, compare its forecasts with a baseline that holds the last measured values constant.

![Camera frame and processed density at 234.53 seconds](figures/Camera_4363_frame_and_density.png)

| Result | Files |
|---|---|
| Road calibration | [Selected points](figures/camera_4363_calibration_points_preview.png), [bird’s-eye view and analysis boundaries](figures/camera_4363_mainline_no_exit_check.png), [vehicle trajectories](figures/camera_4363_first30_car_static_lane_paths.png) |
| Detector comparison | [Speed plot](figures/camera_4363_homography_sensor_speed.png), [five matched windows](tables/camera_4363_homography_sensor_speed_comparison.csv) |
| Forward density | [Full interval](figures/camera_4363_forward_density_full_interval_sigma15ft.png), [30-second zoom](figures/camera_4363_forward_density_zoom_30s_sigma15ft.png) |

## Rerun the analysis

1. Install the dependencies with `python -m pip install -r closeout/requirements.txt` from the repository root.
2. Set `TRAFFICCHECK_DATA_DIR` to the directory containing the saved `capture` and `tracking` folders, or place those folders under `closeout/data`. The full capture, model weights, and generated data stay outside Git.
3. Run [the homography notebook](notebooks/TrafficCheck_homography_density.ipynb) from the repository root, the `closeout` folder, or the `closeout/notebooks` folder. It reads the capture manifest, video segments, raw sensor polls, saved frame and detection tables, and the bundled [calibration points](calibration/camera_4363_calibration_points.csv). It writes results to `closeout/reruns/homography`.
4. Reproduce the paired figure by running `python closeout/tools/make_frame_density_figure.py` from the repository root.

The [tracking notebook](notebooks/TrafficCheck_YOLO_tracking_local.ipynb) uses the saved video and expects `model/yolo11s.pt` under the data directory. It writes new tracks to `closeout/reruns/tracking`. To analyze a fresh tracking run, copy its three tracking CSVs into the data directory’s `tracking` folder.

The [live capture notebook](notebooks/TrafficCheck_simple.ipynb) uses the Virginia 511 camera inventory and the sensor feed configured in `VDOT_SENSOR_URL`. Start the notebook kernel with that environment variable set. The [point picker](tools/pick_homography_points.py) can be used to collect new image-to-road correspondences and saves them under `closeout/reruns/calibration`. The two outer-boundary tools are exploratory. The shipped analysis uses the 12 saved points from one lane.

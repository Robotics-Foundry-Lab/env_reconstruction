# Environment Reconstruction

3D point clouds of the robot's surroundings: the NVBLOX dots of the Navigation tab, rebuilt after
the scan with 2 cm instead of 5 cm between the dots, colours from the photos, and on a smooth path
in which every loop closure of the SLAM is applied. You view them in the feature manager's
**3D Scans** tab, where you can orbit around a model, fly through it or replay the robot's path.

The work is split in two:

| Where | What | Part of this repo |
|---|---|---|
| Robot (Jetson) | records camera images and TF while the feature runs | `.devcontainer/`, `entrypoint.sh`, `src/env_reconstruction` |
| PC with an NVIDIA GPU | turns a recording into a point cloud and uploads it to the robot | `host/` |

```
robot: Navigation (RealSense, TF) ──> env_reconstruction ──> recordings/<id>/bag  (mcap)
                                                                   │  HTTP (feature manager :8080)
PC:    envrec.sh build: download ─> smooth path ─> NVBLOX ─> dots ─> colours from photos ─> .ply
                                                                   │  HTTP upload
robot: models/<name>/cloud.ply ──> 3D Scans tab (three.js points in the browser)
```

## 1. Record a scan (robot)

1. In the feature manager, start **Navigation**. Set **Camera color resolution** to `1280x720`:
   photos of 640x480 give visibly blurrier colours. **VSLAM and Lidar SLAM must be on**: the smooth
   path comes from the Lidar SLAM.
2. Start **Environment Reconstruction**. Each start makes a new recording in
   `recordings/<NNNN>_<date>/`. Stopping the feature closes it.
3. Drive slowly (0.2–0.3 m/s, turn slowly) through the area. The color camera has a rolling
   shutter, so fast turns smear the images. Look at things from several sides and close loops:
   come back to where you started. Driving the same route twice in opposite directions helps a lot.
4. Stop Environment Reconstruction. The recording appears in the 3D Scans tab.

What is recorded, only what the PC pipeline needs (about 8 MB/s, so 0.5 GB per minute):

| Topic | |
|---|---|
| `/camera0/color/image_raw/compressed`, `/camera0/color/camera_info` | JPEG color, 15 Hz |
| `/env_reconstruction/depth`, `/camera0/depth/camera_info` | raw 16 bit depth, 7.5 Hz (`DEPTH_RATE`), throttled from the RealSense splitter's output, i.e. only frames with the IR emitter on |
| `/tf`, `/tf_static` | robot and camera poses |
| `/env_reconstruction/slam_trajectory` | the path of the 2D SLAM (slam_toolbox) with every loop closure applied to the past, every 3 s; the last message counts |

When the recording ends, the log lists messages and rate per topic and warns about missing topics.
Without `slam_trajectory` (Lidar SLAM off, or a recording from before it was stored) the live path is
used instead. It jumps when a loop closes, so walls may appear twice.

The container log (Shell or log tail on the feature card) shows every 10 s the image rates, the
resolution, the bag size and the free disk space. It warns when no images arrive or the color is
only 640x480. Below `MIN_FREE_GB` (10 GB) free on the disk, the recording stops itself.

Delete recordings you no longer need in the 3D Scans tab. Models built from them stay.

## 2. Build the dots (PC)

Requirements: Linux, or Windows with WSL 2; Docker with the NVIDIA Container Toolkit
(`docker run --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi` must work); an NVIDIA GPU
(tested on an RTX 5070 Laptop with 8 GB). Also about 25 GB free disk space for the image.

Get the pipeline from the robot (or from this repo's `host/` folder) and build the image once:

```bash
curl -L http://ROBOT:8080/api/reconstruction/pipeline.tar.gz | tar xz
cd env_reconstruction_host
./envrec.sh setup            # ends with "GPU: NVIDIA GeForce RTX 5070 ..." when the GPU is visible
```

Build a recording. **Copy build command** in the 3D Scans tab gives this line:

```bash
./envrec.sh list  --robot ROBOT:8080
./envrec.sh build --robot ROBOT:8080 --recording 0003_20261222-201500 --name "Kitchen"
```

What it does (the log is also in `work/<recording>/envrec.log`):

1. **download** the bag over Wi-Fi. A bag that is already there is not downloaded again.
2. **smooth path**: the positions of all lidar scans after the last loop closure, joined by the
   odometry in a pose graph. It has no jumps.
3. **NVBLOX** fuses the depth images on this path. Images from fast turns (over 45°/s) are left out.
4. **dots**: the surface voxels of NVBLOX, coloured from the sharpest and closest photos that see them.
5. **upload** to the robot. `meta.json` goes last, so the tab lists the model only once it is complete.

The result is in `work/<recording>/model_nvblox/`:

| File | |
|---|---|
| `cloud.ply` | the point cloud with RGB colours (binary PLY: float x y z, uchar red green blue). Uploaded for the 3D Scans tab; also opens in CloudCompare, MeshLab or Open3D |
| `preview.jpg`, `meta.json` | thumbnail from above and the facts for the tab: size, spacing, camera path |
| `trajectory.json` | the smooth path of the depth camera in the `map` frame |

Options (`./envrec.sh build --help`):

| Option | |
|---|---|
| `--voxel 0.03` | distance between the dots in m (default 0.02). Larger: smaller file and less GPU memory for big areas |
| `--max-depth 3` | leave out what was farther away than this (default 4 m): fewer frayed edges |
| `--bag 0003/bag --no-upload` | build a bag copied by hand to `work/0003/bag` (the path is relative to `work/`), keep the result on the PC |
| `./envrec.sh upload --robot ROBOT:8080 --recording ID --name NAME` | upload again / rename |

## 3. View it (browser)

In the **3D Scans** tab:

- **Orbit**: drag to rotate, right-drag to pan, wheel to zoom.
- **Fly**: drag to look; W A S D to move; Q / E down and up; Shift for 4x speed; the wheel sets
  the speed. On a touch screen, one finger looks and two fingers move.
- **Top view** looks straight down onto the whole model, x to the right as on the map.
- **Double-click** a point: orbit around it (in Fly mode: turn towards it).
- **Measure**: click two points; the distance, its horizontal part and the height difference
  appear. A third click starts a new measurement, Esc stops.
- **Play path** replays the robot's recorded camera path; the timeline next to it moves along
  the path by hand, forwards and backwards, also while paused. Dragging the view or W A S D
  leaves the replay where it is.
- **Speed** is the speed of both Fly mode and the replay (0.05–5 m/s); the wheel changes it while
  flying or replaying.
- **Screenshot** saves the view as PNG. **Hide** folds the controls into a small button.

Settings in the panel (remembered by the browser):

| Setting | |
|---|---|
| Colour | **Photo**: colours from the camera images. **Height**: a colour scale from the floor up (legend top left) |
| Dot size | diameter of the dots; 1.5× their spacing closes the gaps |
| Shading | Eye-Dome Lighting: darkens edges and steps in depth, so the shape reads without lights. Off shows the plain colours |
| Points shown | draws only a share of the points (evenly over the model), for phones and slow PCs |
| Hide above / Hide below | hide everything above or below a height: look into rooms from above, lift furniture off the floor |

**Download** in the list of models gives the `cloud.ply` for CloudCompare and similar tools.
Models are in the robot's `map` frame (x forward, y left, z up, metres). Models of the earlier
Gaussian splatting pipeline (`scene.sog`) are still shown, with fewer settings.

The page needs WebGL 2 and loads the whole model, 15 bytes per point (about 4 MB per room at
2 cm), over the robot's Wi-Fi.

## Files

```
.devcontainer/          robot container (ROS 2 Humble): rosbag2 mcap, topic_tools
entrypoint.sh           one recording per container start
src/env_reconstruction  scan_monitor: rates, resolution, size, disk guard; writes recording.json
recordings/             bags (not in git)
models/                 uploaded models (not in git)
host/                   PC pipeline: Dockerfile (CUDA 12.8, nvblox_torch 0.0.10),
                        envrec.sh, envrec/ (bagdata, path, dots, export, robot)
```

The feature manager's side (the 3D Scans tab and the `/api/reconstruction` endpoints) lives in
`feature_manager`: `feature_manager/reconstruction.py` and `web/scans/` (`points.js` draws the
point clouds). The folders it serves are
set under `reconstruction:` in `features.yml`.

## Limits

- The model shows the scene as it was. People or doors that moved during the scan become
  blurry ghosts.
- What the depth camera never saw or can't measure is missing: behind furniture, windows, mirrors,
  black surfaces, anything beyond 4 m. Edges seen only briefly from far away look frayed.
- The camera sits 12 cm above the floor, pitched 15° up. Table tops and anything high up were
  seen only from below.
- A recording cut off by a power loss has no `metadata.yaml` and is listed as *not closed*. The
  pipeline cannot read it as it is; the data up to the last ~1.5 s is in the mcap file, though.

# Environment Reconstruction

Photorealistic 3D models of the robot's surroundings (Gaussian splatting), much sharper than the
live NVBLOX map. You view them in the feature manager's **3D Scans** tab, where you can orbit
around a model, fly through it or replay the robot's camera path.

The work is split in two:

| Where | What | Part of this repo |
|---|---|---|
| Robot (Jetson) | records camera images and TF while the feature runs | `.devcontainer/`, `entrypoint.sh`, `src/env_reconstruction` |
| PC with an NVIDIA GPU | turns a recording into a model and uploads it to the robot | `host/` |

```
robot: Navigation (RealSense, TF) ──> env_reconstruction ──> recordings/<id>/bag  (mcap)
                                                                   │  HTTP (feature manager :8080)
PC:    envrec.sh build: download ─> keyframes + depth ─> COLMAP poses ─> gsplat training ─> .sog
                                                                   │  HTTP upload
robot: models/<name>/scene.sog ──> 3D Scans tab (Spark renderer in the browser)
```

## 1. Record a scan (robot)

1. In the feature manager, start **Navigation**. Set **Camera color resolution** to `1280x720`:
   models trained on 640x480 images are visibly blurrier. VSLAM and Lidar SLAM should be on,
   because the recording needs the robot's poses in `map`.
2. Start **Environment Reconstruction**. Each start makes a new recording in
   `recordings/<NNNN>_<date>/`. Stopping the feature closes it.
3. Drive slowly (0.2–0.3 m/s, turn slowly) through the area. The color camera has a rolling
   shutter, so fast turns smear the images. Look at things from several sides and close loops:
   come back to where you started. Driving the same route twice in opposite directions helps a lot.
4. Stop Environment Reconstruction. The recording appears in the 3D Scans tab.

What is recorded (about 32 MB/s, so 1.9 GB per minute; `RECORD_STEREO=false` saves more than half):

| Topic | |
|---|---|
| `/camera0/color/image_raw/compressed`, `/camera0/color/camera_info` | JPEG color, 15 Hz |
| `/env_reconstruction/depth`, `/camera0/depth/camera_info` | raw 16 bit depth, 15 Hz (`DEPTH_RATE`), as NVBLOX uses it, throttled from the RealSense splitter's output, i.e. only frames with the IR emitter on |
| `/tf`, `/tf_static`, `/odometry/filtered` | robot and camera poses |
| `/env_reconstruction/slam_trajectory` | the path of the 2D SLAM (slam_toolbox) with every loop closure applied to the past, every 3 s; the last message counts |
| `/scan`, `/odom_wheel`, `/camera0/gyro/sample`, `/camera0/accel/sample`, `/visual_slam/tracking/odometry` | the inputs of the SLAM, to run it again |
| `/camera0/realsense_splitter_node/output/infra_1`, `infra_2`, `/camera0/infra1/camera_info`, `infra2` | stereo images of the visual SLAM, 30 Hz, about 18 MB/s (`RECORD_STEREO`) |

When the recording ends, the log lists messages and rate per topic and warns about missing topics.
The path needs the 2D SLAM of Navigation to run during the scan. `--method cloud` uses it when the
recording has one, otherwise it finds loop closures in the photos.

The container log (Shell or log tail on the feature card) shows every 10 s the image rates, the
resolution, the bag size and the free disk space. It warns when no images arrive or the color is
only 640x480. Below `MIN_FREE_GB` (10 GB) free on the disk, the recording stops itself.

Delete recordings you no longer need in the 3D Scans tab. Models built from them stay.

## 2. Build the model (PC)

Requirements: Linux, or Windows with WSL 2; Docker with the NVIDIA Container Toolkit
(`docker run --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi` must work); an NVIDIA GPU
with 8 GB or more (RTX 30/40/50). It was written for an RTX 5070 Laptop (8 GB, Blackwell,
CUDA 12.8). Also about 30 GB free disk space.

Get the pipeline from the robot (or from this repo's `host/` folder) and build the image once.
The build takes about 20 minutes, because it compiles gsplat:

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

Steps (the log is also in `work/<recording>/envrec.log`; finished steps are skipped on a rerun):

1. **download**: the bag over Wi-Fi, about 5–10 min for 5 GB.
2. **extract**: keyframes, by default at most 500, one per 12 cm or 6°. Each is the sharpest image
   of its half second. They are undistorted. The depth image nearest in time is reprojected into
   the color camera, with the robot's motion between both timestamps taken into account.
3. **poses**: COLMAP (SIFT on the CPU). It matches only image pairs that the robot poses say can
   overlap, including loop closures, then maps incrementally. A RANSAC similarity transform then
   puts the result in metres in `map`. If COLMAP registers fewer than 60% of the keyframes or
   disagrees with the robot, the robot poses are used instead (blurrier). This takes 10–20 min.
4. **train**: gsplat with the MCMC strategy, 30k steps.
   - It starts from the depth images, which give a dense metric point cloud.
   - The loss is L1 + SSIM on color, plus the relative depth error. The depth term keeps blank
     walls and floors solid.
   - A colour correction per image compensates the auto exposure.
   - It takes about 25–40 min on a laptop RTX 5070 at 1M splats. The log shows PSNR, the splat
     count, GPU memory and the time left.
5. **export and upload**:
   - Splats that are transparent, huge or outside the scanned area are removed.
   - `scene.ply` is compressed to `scene.sog` (PlayCanvas splat-transform, about 15–20 MB for
     1M splats).
   - `scene.sog`, `preview.jpg` and `meta.json` (bounds, camera path, PSNR on held-out images)
     go to the robot. `meta.json` goes last, so the tab lists the model only once it is complete.

Useful options (`./envrec.sh build --help`):

| Option | |
|---|---|
| `--max-splats 600000` | less GPU memory and a smaller file (if training runs out of memory) |
| `--downscale 2` | train on 640x360: about 3x faster, less detail |
| `--steps 15000` | a quick preview |
| `--poses robot` | skip COLMAP |
| `--redo train` | train again with other settings. `--redo extract` starts over after the download |
| `--bag 0003/bag --no-upload` | build a bag copied by hand to `work/0003/bag` (the path is relative to `work/`), keep the result on the PC |
| `./envrec.sh upload --robot ROBOT:8080 --recording ID --name NAME` | upload again / rename |

### The simple method: `--method fusion`

```bash
./envrec.sh build --robot ROBOT:8080 --recording 0003_20261222-201500 --method fusion
```

It averages all depth images into one solid surface and colours it from the keyframes. There is no
COLMAP and no training, so it takes a few minutes. The result is in `work/<recording>/model_fusion/`
and doesn't replace a trained model. It opens in the same 3D Scans tab.

| | `splats` (default) | `fusion` |
|---|---|---|
| Needs | many sharp, overlapping photos | depth images and the robot's poses |
| Looks best | close to the robot's path | from anywhere, also from above |
| Detail | photorealistic | about 1-2 cm, coarser in large rooms (`--voxel`, `--max-splats`) |
| Missing | nothing, but badly seen areas turn into fog | windows, mirrors, areas beyond 4 m or never seen |

To upload it again: `./envrec.sh upload ... --method fusion`.

### Point cloud with loop closures: `--method cloud`

```bash
./envrec.sh build --robot ROBOT:8080 --recording 0003_20261222-201500 --method cloud
```

Shows only what the camera measured: nothing is trained or filled in. The live `map -> odom`
correction jumps when the robot's SLAM closes a loop, and everything recorded before keeps its old
pose. So the whole path is solved again: smooth odometry, plus loop closures found by matching photos
of the same place, in one pose graph. Then all depth images go into one cloud, coloured by the photos.
The result is in `work/<recording>/model_cloud/`:

| File | |
|---|---|
| `cloud.ply` | the full point cloud with RGB colours, for CloudCompare, MeshLab or Open3D |
| `scene.ply`, `scene.sog` | evenly thinned (`--max-splats`), as small round splats for the 3D Scans tab |
| `trajectory.json` | the corrected camera path in the `map` frame |

## 3. View it (browser)

In the **3D Scans** tab:

- **Orbit**: drag to rotate, right-drag to pan, wheel to zoom.
- **Fly**: drag to look; W A S D to move; Q / E down and up; Shift for 4x speed; the wheel sets
  the speed. On a touch screen, one finger looks and two fingers move.
- **Fly camera path** replays the robot's recorded camera path.
- **Cut above** hides everything above a height, to look into rooms from above.
- Models are in the robot's `map` frame (x forward, y left, z up, metres).

The page needs WebGL 2 and loads the whole model, about 15–20 MB, over the robot's Wi-Fi.

## Files

```
.devcontainer/          robot container (ROS 2 Humble): rosbag2 mcap, topic_tools
entrypoint.sh           one recording per container start
src/env_reconstruction  scan_monitor: rates, resolution, size, disk guard; writes recording.json
recordings/             bags (not in git)
models/                 uploaded models (not in git)
host/                   PC pipeline: Dockerfile (CUDA 12.8, COLMAP, gsplat 1.5.3, splat-transform),
                        envrec.sh, envrec/ (bagdata, sfm, train, fuse, slam, cloud, export, robot)
```

The feature manager's side (the 3D Scans tab and the `/api/reconstruction` endpoints) lives in
`feature_manager`: `feature_manager/reconstruction.py` and `web/scans/`. The folders it serves are
set under `reconstruction:` in `features.yml`.

## Limits

- The model shows the scene as it was. People or doors that moved during the scan become
  blurry ghosts.
- Areas the camera saw only from far away, or only once, stay blurry. Mirrors, windows and
  blank surfaces may come out wrong.
- The camera sits 12 cm above the floor, pitched 15° up. Table tops and anything high up were
  seen only from below.
- A recording cut off by a power loss has no `metadata.yaml` and is listed as *not closed*. The
  pipeline cannot read it as it is; the data up to the last ~1.5 s is in the mcap file, though.

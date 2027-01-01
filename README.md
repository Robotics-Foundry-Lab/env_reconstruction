# Environment Reconstruction

3D point clouds of the robot's surroundings: the NVBLOX dots of the Navigation tab, rebuilt after
the scan with 2 cm instead of 5 cm between the dots, colours from the photos, and on a smooth path
in which every loop closure of the SLAM is applied. You view them in the feature manager's
**3D Scans** tab, where you can orbit around a model, fly through it, replay the robot's path or
watch the model build up as the robot saw it. The PC also finds the floor, the walls, the ceiling and
objects such as tables and chairs, which the tab shows with 3D boxes.

The work is split in two:

| Where | What | Part of this repo |
|---|---|---|
| Robot (Jetson) | records camera images and TF while the feature runs | `.devcontainer/`, `entrypoint.sh`, `src/env_reconstruction` |
| PC with an NVIDIA GPU | turns a recording into a point cloud and uploads it to the robot | `host/` |

```mermaid
flowchart TB
    subgraph robot1["Robot, while driving"]
        direction LR
        nav["Navigation:<br/>camera, lidar, SLAM"] --> rec["Environment Recording"] --> bag[("recordings/&lt;id&gt;/bag")]
    end
    subgraph pc["PC with GPU: envrec.sh build"]
        direction LR
        path["correct<br/>the path"] --> fuse["fuse the<br/>depth images"] --> dots["surface voxels<br/>become dots"] --> col["colours from<br/>the photos"] --> scene["find floor,<br/>walls, objects"]
    end
    subgraph robot2["Robot, afterwards"]
        direction LR
        model[("models/&lt;name&gt;/cloud.ply")] --> tab["3D Scans tab<br/>in the browser"]
    end
    robot1 -- "download over Wi-Fi" --> pc -- "upload over Wi-Fi" --> robot2
```

Sections 1 to 3 say how to use it, [How it works](#how-it-works) explains the path correction and
how the point cloud is made.

## 1. Record a scan (robot)

1. In the feature manager, start **Navigation**. Set **Camera color resolution** to `1280x720`:
   photos of 640x480 give visibly blurrier colours. **VSLAM and Lidar SLAM must be on**: the smooth
   path comes from the Lidar SLAM.
2. Start **Environment Recording** (this repo's container). It only records, the
   model is built on the PC. Each start makes a new recording in `recordings/<NNNN>_<date>/`.
   Stopping the feature closes it.
3. Drive slowly (0.2–0.3 m/s, turn slowly) through the area. The color camera has a rolling
   shutter, so fast turns smear the images. Look at things from several sides and close loops:
   come back to where you started. Driving the same route twice in opposite directions helps a lot.
4. Stop Environment Recording. The PC's page (`./envrec.sh gui`, section 2) and
   `./envrec.sh list` show it.

What is recorded, only what the PC pipeline needs (about 13 MB/s, so 0.8 GB per minute):

| Topic | |
|---|---|
| `/camera0/color/image_raw/compressed`, `/camera0/color/camera_info` | JPEG color, 15 Hz |
| `/env_reconstruction/depth`, `/camera0/depth/camera_info` | raw 16 bit depth, 7.5 Hz (`DEPTH_RATE`), throttled from the RealSense splitter's output, i.e. only frames with the IR emitter on |
| `/env_reconstruction/infra1`, `/env_reconstruction/infra2`, `/camera0/infra1/camera_info`, `/camera0/infra2/camera_info` | left and right infrared picture without the IR dots, always both of the same moment, 7.5 pairs per second (`INFRARED_RATE`, 5 MB/s; 0 switches it off). The PC can work out [distances with sharper edges](#0-distances-from-the-infrared-pictures-optional) from them |
| `/tf`, `/tf_static` | robot and camera poses |
| `/env_reconstruction/slam_trajectory` | the path of the 2D SLAM (slam_toolbox) with every loop closure applied to the past, every 3 s; the last message counts |

When the recording ends, the log lists messages and rate per topic and warns about missing topics, and if less than 70 % of the
depth images or infrared pairs arrived: then parts of the way are missing in the model.
Without `slam_trajectory` (Lidar SLAM off, or a recording from before it was stored) the live path is
used instead. It jumps when a loop closes, so walls may appear twice.

The container log (Shell or log tail on the feature card) shows every 10 s the image rates, the
resolution, the bag size and the free disk space. It warns when no images arrive or the color is
only 640x480, or when too few depth images arrive. Below `MIN_FREE_GB` (10 GB) free on the disk, the recording stops itself.

Delete recordings you no longer need, they fill the robot's disk. Models built from them stay. The PC's
page cannot do that yet:

```bash
curl -X DELETE http://ROBOT:8080/api/reconstruction/recordings/0003_20261222-201500
```

## 2. Build the dots (PC)

Requirements: Linux, or Windows with WSL 2; Docker with the NVIDIA Container Toolkit
(`docker run --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi` must work); an NVIDIA GPU
(tested on an RTX 5070 Laptop with 8 GB). Also about 25 GB free disk space for the image.

Get the pipeline from the robot (or from this repo's `host/` folder) and build the image once:

```bash
curl -L http://ROBOT:8080/api/reconstruction/pipeline.tar.gz | tar xz
cd env_reconstruction_host
./envrec.sh setup            # ends with "GPU: NVIDIA GeForce RTX 5070 ..." when the GPU is visible
./envrec.sh login            # once, for SAM 3, see below
```

SAM 3 finds the objects, and Meta gives it only to approved Hugging Face accounts: ask for access on
[its page](https://huggingface.co/facebook/sam3), then create a token under
[Settings > Access Tokens](https://huggingface.co/settings/tokens) that may read gated repos, and paste
it after `login`. It is stored in `work/.cache/huggingface/token`, readable only for you. Without it
the dots are built all the same, but the analysis finds only floor and walls.

Build a recording, here in the terminal or [in the browser](#all-steps-in-the-browser):

```bash
./envrec.sh list  --robot ROBOT:8080
./envrec.sh build --robot ROBOT:8080 --recording 0003_20261222-201500 --name "Kitchen"
```

This downloads the bag (only once), corrects the path, fuses the depth images, makes and colours the
dots, and uploads the model. `meta.json` goes last, so the tab lists the model only once it is
complete. The log is also in `work/<recording>/envrec.log`.

The result is in `work/<recording>/model_nvblox/`:

| File | |
|---|---|
| `cloud.ply` | the point cloud with RGB colours (binary PLY: float x y z, uchar red green blue). Uploaded for the 3D Scans tab; also opens in CloudCompare, MeshLab or Open3D |
| `preview.jpg`, `meta.json` | thumbnail from above and the facts for the tab: size, spacing, camera path |
| `trajectory.json`, `camera.json` | the smooth path of the depth camera in the `map` frame, and the measured error of its distances |
| `photo_0012.jpg` | the photo at this place of the camera path, 960 px wide; those of the objects have all pixels |
| `cloud_nvblox.ply` | after the analysis: the dots as NVBLOX made them, without the added parts |

Options (`./envrec.sh build --help`):

| Option | |
|---|---|
| `--voxel 0.03` | distance between the dots in m (default 0.02). Larger: smaller file and less memory for very big areas |
| `--max-depth 3` | leave out what was farther away than this (default 4 m): fewer frayed edges |
| `--distances infrared` | work out the distances from the camera's infrared pictures: [sharper edges, but slower and not more exact](#0-distances-from-the-infrared-pictures-optional) |
| `--bag 0003/bag --no-upload` | build a bag copied by hand to `work/0003/bag` (the path is relative to `work/`), keep the result on the PC |
| `./envrec.sh upload --robot ROBOT:8080 --recording ID --name NAME` | upload again / rename |
| `./envrec.sh photos --recording ID` | adds the photos for [*Real photos*](#3-view-it-browser) to a model of an older version, takes seconds |
| `./envrec.sh upload … --only-cloud` | only the dots, and the photos of the path, without boxes and names. Objects that the robot has for this model go |

### All steps in the browser

```bash
./envrec.sh gui --robot ROBOT:8080     # then open http://localhost:8090
```

The page runs the same steps as `build`, one by one or all together, and shows what each one makes:

| Step | Shows |
|---|---|
| Recording | the recordings on the robot and on this PC; downloads one |
| Match the scans | only for merged scans: each scan in its colour, and photos with the details they have in common |
| Quick preview | optional: [rough dots in seconds](#quick-preview), to see what the scan covers |
| Camera path | the corrected path next to the live one, with its jumps, and the odometry alone |
| Point cloud | the dots; spacing, depth range and the source of the distances can be set |
| Find objects | *Swap with the earlier result* brings back the objects from before the last search, with your names and deletions, and again swaps them back; one earlier result is kept per scan, until the point cloud is built again. *Photos to search*: all, or only every 2nd to 10th for a quick result. Every photo with the outlines found in it while the search runs, then the names the language model gives; in 3D the floor, walls and objects in their own colours |
| Check objects | the 3D boxes, and a list with the objects of one kind in one row that unfolds; a click on its title minimizes it. Click an object to see its photos; rename it (F2 or double-click) or delete it (Del); Ctrl+Z undoes, deleted ones can be restored. *Min. confidence* hides unsure objects and can delete them together. *3D models* shows, if *Dots* is off, an [example model](#3-view-it-browser) at the place of each object |
| Upload | sends the model with your changes to the robot, or without *With the objects* only the dots |

**Build and upload, without objects** is the fastest way to the robot: it skips the search for objects, which
takes most of the time. The objects can still be found later and uploaded then.

**3D view** at the top switches to the same view as the robot's [3D Scans tab](#3-view-it-browser): fly, measure, cut, floor
plan, replay. It needs no robot.

Changes are saved at once in `model_nvblox/found/`, next to what the analysis found; `./envrec.sh upload`
sends them too. Building the dots or finding the objects again removes them (the page asks first).
`envrec.sh` needs no `sudo` if you are in the `docker` group (`sudo usermod -aG docker $USER`, once).
The page has no password and is only reachable from this PC (`--host 0.0.0.0` opens it to the network,
`--port` changes the port). Ctrl+C in the terminal stops it, and a step that is running.

### Quick preview

*Quick preview* in the browser, or `./envrec.sh preview --recording ID`, makes a rough point cloud in `work/<recording>/preview.ply`:

| Recording | Preview | Point cloud |
|---|---|---|
| 0007, a flat | 9 s | a few minutes |
| 0010, outdoors | 9 s | about 5 min |
| 0005, a drive of 13 min through corridors | 39 s | about 15 min |

It fits the path to the depth images only, then puts the dots of every few depth images into cells of 3 cm,
coloured by the photo of the same moment, and drops what only one image saw. So walls are thicker, shiny
floors without distances stay empty, and outdoors things may be doubled. It doesn't touch the point cloud or
the objects, and no other step needs it. A merged scan can have one after *Match the scans*; a new match removes it.

### Merge several scans

Several recordings of the same room, or of rooms that overlap, can become one model: what one drive did
not see comes from another. In the browser click **Merge scans…**, tick the recordings (2 to 8, they must be on
this PC) and click *Find the match*. Then the scans appear on top of each other, each in its colour. If
they fit, *Build and find objects* builds one point cloud and finds the objects, as for a single scan.
Or in the terminal:

```bash
./envrec.sh merge --recordings 0002_20261223-211029,0004_20261223-211958   # prints the id of the result
./envrec.sh build --robot ROBOT:8080 --recording merged_20261225-122848
```

- The scans may start anywhere, face any direction and be taken at another time of day. They need a part of the room
  in common, best seen from a similar direction.
- A scan that matches none of the others is left out, and the page says so.
- All scans must come from the same kind of depth camera at the same resolution, and from one floor of the building.
- What moved between the recordings (chairs, people) can appear twice or blurred.
- *Remove this merge* deletes only the merged model; the recordings stay.

### Floor, walls and objects

`build` ends with an analysis of the scan. If it fails, the model is uploaded without it. For a
model built earlier, or to look for other things, run it alone; the dots are not built again:

```bash
./envrec.sh analyse --robot ROBOT:8080 --recording 0003_20261222-201500
./envrec.sh analyse --robot ROBOT:8080 --recording 0003_20261222-201500 --objects "chair,printer,fire extinguisher"
```

| Option of `build` and `analyse` | |
|---|---|
| `--objects "chair,printer"` | English words to look for instead of the usual furniture (`WORDS` in `host/envrec/objects.py`) |
| `--every 10` | search only every 10th photo: a quick look, see below |
| `--no-names` | keep the detector's words, without the vision language model |
| `--no-arrange` | leave boxes and walls as they were found, not [fitted together](#floor-walls-and-objects-in-the-point-cloud) |
| `--no-objects` | only floor, walls and ceiling; needs no models |
| `--no-scene` (`build` only) | no analysis at all |

**A quick first look:** `--every 5` or `--every 10` (in the browser *Photos to search*) searches only the sharpest photo of
every 5 or 10. The dots don't change, only the search gets faster. Recording 0006, 128 objects with all photos:

| | Build and analysis | Of these objects |
|---|---|---|
| all photos | about 6 min | all |
| `--every 5` | 3.0 min | 80 % |
| `--every 10` | 1.9 min | 51 % |

Normally an object must be seen in two photos. Here one is enough if SAM 3 is sure, so a few more are wrong. Run the search again with all photos
before you rename or delete objects.

At the end the walls are closed to rooms with right angles, and the boxes are [fitted together](#floor-walls-and-objects-in-the-point-cloud):
pictures and windows lie flat on their wall, and what was found twice is one object. For a scan that was analysed
before, this alone takes seconds; new names and deleted objects stay:

```bash
./envrec.sh arrange --recording 0003_20261222-201500
./envrec.sh arrange --recording 0003_20261222-201500 --off    # back to the boxes and walls as they were found
```

In the GUI this is the switch **Fit the boxes to each other and to the walls** in the step *Check objects*. Both results are kept, so
you can switch back and forth. The robot gets the one that is on with the next upload.

It adds to the model: `scene.json` (floor, walls, objects with their boxes), `points.bin` (for each
dot, the part it belongs to and when the camera first saw it) and `photo_*.jpg`, up to three photos per
object: the surest detections from directions at least 10° apart, or if the robot saw it only from
about one side, the photos that differ most.

The first run downloads the models from Hugging Face into `work/.cache` (about 13 GB) and needs
[`./envrec.sh login`](#2-build-the-dots-pc). They run one after the other and need up to 6 GB of free
GPU memory; the analysis takes about 4.5 s per photo, 4 min
for a room. With `--objects` the detector's words stay as they are.
After that no internet is needed. Photos go only to your robot, never to the internet. **If your pipeline is older than
this feature, or from before SAM 3 or Boxer**, run `./envrec.sh update --robot ROBOT:8080` and `./envrec.sh setup` first: the image
needs new packages. SAM 3 also needs the `login` once.

## 3. View it (browser)

In the **3D Scans** tab:

- **Orbit**: drag to rotate, right-drag to pan, wheel to zoom. Zooming in goes on past the point you
  orbit around; double-click a point to turn around that one.
- **Fly**: drag to look; W A S D to move; Q / E down and up; Shift for 4x speed; the wheel sets
  the speed. On a touch screen, one finger looks and two fingers move.
  Phones get smaller boxes with short texts; the speed shows while flying or replaying.
- **Top view** looks straight down onto the whole model, x to the right as on the map.
- **Double-click** a point: orbit around it (in Fly mode: turn towards it).
- **Measure** (card at the top left) **> Distance**: click two points; the distance, its horizontal part and the height difference
  appear. A third click starts a new measurement.
- **Waypoints** (checkbox of the distance tool, off by default): every click adds a point, and the
  length of each section and the total along all points appear, with the straight distance and the height
  difference from start to end. Drag a point to move it or a line to add a point in between;
  **Undo point** or Backspace removes the last one, **Reset** or Esc starts over.
- **Measure > Area**: click the corners of a polygon; close it with a click on the first corner, a
  double-click or Enter (Backspace removes the last corner). Shows the area in the polygon's own
  plane, so walls and slopes work too, its floor plan and the perimeter. It says so when the
  corners don't lie in one plane: the area is then that of the polygon projected onto its mean plane.
- **Drag a corner** (or an end of a distance) over the model to move it; the values follow.
- **Several areas**: click beside a finished area to start the next one, click on an area to
  select it. The status line shows the selected area and the total (overlaps count twice). While
  drawing, a click on another area's corner takes over exactly that corner. Areas stay until they
  are deleted, the page is reloaded or another model is shown.
- **Add a corner** to a closed area: drag an edge (e.g. at its white handle), or click it.
- **Undo corner** removes the last corner while drawing, **Delete area** the selected area,
  **Reset** / **Reset all** everything measured. Esc or the Delete key removes the
  unfinished or selected one; with none left, Esc leaves the tool.
- **Right-click**, or hold a finger still for half a second, while measuring: delete the corner or area under the mouse, or all areas, or add
  a corner on an edge.
- **Play path** replays the robot's recorded camera path; the timeline next to it moves along
  the path by hand, forwards and backwards, also while paused. Dragging the view or W A S D
  leaves the replay where it is.
- **Build up** plays the scan again: the dots appear in the order in which the camera saw them, with the
  robot at its place. You can turn and zoom meanwhile.
- **Objects**: a click on a box's object, in the model or in the list, selects it, shows its size and
  flies there. Several of a kind share one row of the list that unfolds, and a click on the list's title folds all
  of it. A second click in the list, or a click beside it, goes back to all of them.
- **Photos of an object**: the selected object shows up to three photos it was found in (top left), from
  different directions if there are any, with the confidence of each and its angle to the first. Click one to see the whole photo with the outline.
- **Cut box**: drag the six white dots to cut the model open from any side.
- **Floor plan**: the outline of the rooms with few straight edges, wall lengths and the area, to look at
  (click to zoom) or save as PNG. It comes from the slice of the dots between 1.0 and 1.5 m height and
  needs no analysis. All walls are drawn at right angles; dashed edges are where no wall was seen. The
  checkbox **Objects** adds the boxes and names of those in the room, lined up with the walls and moved
  inside by up to 60 cm where the simplified walls would cut through them.
- **Speed** is the speed of both Fly mode and the replay (0.05–5 m/s); the wheel changes it while
  flying or replaying.
- **Real photos** shows on the path what the robot's camera saw, instead of the model from the same place; click again to
  compare. There is one photo about every 12 cm or 6°. `build` and `analyse` save them, 15 to 20 MB per scan, and every upload includes them: people in
  the recording can be seen in them on the robot's page.
- **Screenshot** saves the view as PNG, or the real photo that is shown. **Hide** folds the controls into a small button.

Settings in the panel (remembered by the browser):

| Setting | |
|---|---|
| Show | **Dots**: the point cloud. **Boxes**: the objects' boxes together with the dots; untick *Dots with the boxes* for only the boxes, the floor and the walls. **3D models**: also an example model of its kind in each box, such as a chair or a sofa. Its place, size and colour come from the scan, and usually the side it faces; its shape is not the real one. Objects without a model of their kind are plain blocks |
| Colour | **Photo**: colours from the camera images. **Height**: a colour scale from the floor up (legend top left). **Distance**: a heatmap of the distance from where you look, red is near and blue far; it follows the camera, also during **Play path**. **Parts**: floor, walls, ceiling and each object in its own colour |
| Dot size | diameter of the dots; 1.5× their spacing closes the gaps |
| Shading | Eye-Dome Lighting: darkens edges and steps in depth, so the shape reads without lights. Off shows the plain colours |
| Points shown | draws only a share of the points (evenly over the model), for phones and slow PCs |
| Hide above / Hide below | hide everything above or below a height: look into rooms from above, lift furniture off the floor |
| Show object boxes | the 3D boxes with their names |
| Min. confidence | hides the objects the detector was less sure of: boxes, list and floor plan. The dots stay |

Build up, Parts and the objects need the [analysis](#floor-walls-and-objects); models without
it show everything else.

**Download** in the list of models gives the `cloud.ply` for CloudCompare and similar tools.
Models are in the robot's `map` frame (x forward, y left, z up, metres).

The page needs WebGL 2 and loads the whole model, 15 bytes per point, 19 with the analysis (about 5 MB per room at
2 cm), over the robot's Wi-Fi.

## How it works

A depth image says how far away things are *from the camera*. To put hundreds of them together into
one model, the pipeline has to know where the camera was for each one. An error of a few
centimetres is enough to show a wall twice. So the work has two parts: first
[the path](#the-path-of-the-camera), then [the point cloud](#from-depth-images-to-the-point-cloud).

### The path of the camera

#### Why the live path isn't good enough

While driving, the robot knows its pose from two sources:

- **Odometry** (`odom` → `base_footprint`): wheels, IMU and visual SLAM, fused by an EKF. It is
  smooth and very accurate over short distances, but small errors add up: it *drifts*.
- **Lidar SLAM** (`map` → `odom`, slam_toolbox): compares each lidar scan with the map and corrects
  the drift. When the robot comes back to a known place, it finds a *loop closure*: "this scan was
  taken where I was a minute ago". The error collected on the way is then spread over the whole loop.

The live pose changes at once when a loop closes. It *jumps*. Everything recorded before the
jump keeps the old, wrong pose:

![Left: the live path drifts and jumps when the loop closes, and a wall appears twice. Right: the path after the pose graph has no jump and every wall appears once.](docs/path_correction.png)

*A made-up lap with exaggerated drift, corrected by the real `path.py`. Black: the walls as the
depth images would place them. Drawn by [docs/figures.py](docs/figures.py).*

TF, and so the bag, only has the correction that was valid at each moment. The recorder therefore
also stores where slam_toolbox puts **all** its earlier scans, every 3 s
(`/env_reconstruction/slam_trajectory`). The last of these messages contains every loop closure of
the recording, also for the scans before it.

#### Two pose graphs

A pose graph is a net of poses (*nodes*) and measurements between them (*edges*). Solving it means
moving the nodes until they fit all measurements as well as possible, the precise ones more than the
vague ones. Two graphs are involved:

```mermaid
flowchart TB
    subgraph g1["Graph 1: slam_toolbox, live on the robot"]
        direction LR
        scans["lidar scans"] --> match["match with<br/>the map"] --> graph1["pose graph of<br/>all scans"]
        scans --> loop["find<br/>loop closures"] --> graph1
    end
    subgraph g2["Graph 2: path.py, on the PC"]
        direction LR
        fix["corrected x, y<br/>of all scans"] --> graph2["pose graph:<br/>scans + odometry"]
        odom["odometry<br/>between the scans"] --> graph2
        graph2 --> smooth["pose of every<br/>depth image"]
    end
    g1 -- "slam_trajectory" --> g2
```

Graph 1 finds the loops. Graph 2 doesn't look for loops itself: they are already in the corrected
positions. It is needed because those positions alone are not a camera path. There is only about
one per 0.6 s, they are not exact to the millimetre, and slam_toolbox gives them without heading or time.
The recorder adds the time and the live pose of each scan, and graph 2 joins them with the odometry:

```mermaid
flowchart LR
    M(("map<br/>origin"))
    S1(("scan 1")) == "odometry" ==> S2(("scan 2")) == "odometry" ==> S3(("scan 3")) == "odometry" ==> S4(("scan n"))
    M -. "corrected position" .-> S1
    M -.-> S2
    M -.-> S3
    M -.-> S4
```

| Edge | Measures | Assumed error (σ) |
|---|---|---|
| odometry, scan *i* → *i+1* | the motion between two scans | 3 mm + 5 % of the distance; 0.002 rad + 4 % of the turn |
| SLAM, map origin → scan *i* | the position after all loop closures | 5 mm |
| | the heading | 0.01 rad (0.6°) + 0.01 rad per cm that loop closures moved the scans within 1 m of path |

The heading is the live one. It is right unless a loop closure turned the scan afterwards, and a
turn also moves the scans nearby. So where scans moved a lot, the graph trusts the stored heading
less and lets the odometry and the corrected positions decide.

With the pose $T_i$ of scan $i$ and the measured motion $Z_{ij}$ from $i$ to $j$, the solver looks
for the poses with the smallest sum of squared errors, each divided by its σ:

```math
\min_{T_1 \dots T_n} \sum_{(i,j)} \left\lVert \frac{\mathrm{Log}\left(Z_{ij}^{-1}\, T_i^{-1}\, T_j\right)}{\sigma_{ij}} \right\rVert^2
```

$T_i^{-1} T_j$ is the motion according to the path and $\mathrm{Log}$ writes its difference from the
measured one as six numbers, three for the shift and three for the turn. `solve_graph()` does this
with the Gauss-Newton method on sparse matrices, in at most 20 steps.

#### From the scans to every depth image

Between two scans, the odometry fills in the path. At each scan, the solved pose gives the
correction that has to be put before the odometry, $C_i = T_i O_i^{-1}$ with the odometry pose $O_i$.
For a depth image between two scans, both corrections are applied to its odometry pose and the two
results are blended by time. The correction changes gradually this way, and never jumps. After the last
stored scan the live pose is used: nothing was corrected any more.

#### Fitting the path to the depth images

This path is right to a few centimetres. That is not enough for a table leg: in each image it would lie in another
place, and the average of all images would wipe it out. So `refine.py` compares the depth images themselves. It
takes an image every 8 cm or 4° and pairs it with those right after it and with up to ten others that looked at the
same place at another time. The surface in one has to lie on the surface in the other. All poses are solved
together, held by the odometry between them and by the path above. It takes seconds, half a minute for a
building.

On the way, two errors of the camera are measured for each recording:

- **Its direction.** The floor has to be flat and level. The camera turned out to be 0.6 to 0.8° off its description.
- **Its distances.** The error of a stereo camera grows with the square of the distance. With it the path gets
  longer than the lidar says, so the right correction is the one that keeps its length. Here the camera
  measured about 2.5 cm too far at 1 m and 10 cm at 2 m. Without the correction, the ceiling was at 2.6 m instead of 2.4 m.

| | 0006 | 0007 |
|---|---|---|
| the same surface in two images, before: more than 5 cm apart | 22 % | 23 % |
| after | 10 % | 9 % |

If the result isn't better, or a pose moves by more than 50 cm, the path stays as it was.

#### Fitting the path to the photos

Outdoors that is not enough: depth images reach 4 m and show little but the ground there, wheels slip on paving, and
the lidar finds few walls. Photos show far more, and things far away tell exactly how the camera turned. So
`visual.py` finds up to 2000 details (SIFT) in the photo of each depth image and looks for them in the photos right
after it and in those of the same place at another time. Each detail lies on a ray from the first camera, at
an unknown distance; where it should be in the other photos and where it is differ by some pixels. `refine.py` moves
the cameras until they don't, together with the surfaces and the odometry. With photos, it also compares depth images that look the
opposite way, as on the way back along the same fence.

A tenth of the photos is left out and only checks the result. It is used if these fit better than before, and
the depth images, also those that look the opposite way, don't fit worse. Otherwise the path from the depth images stays.

Surfaces seen again more than 15 s later from the opposite side, more than 5 cm apart:

| | only depth images | with photos | time |
|---|---|---|---|
| 0010, outdoors | 68 % | 14 % | 2 min |
| 0005, a building | 18 % | 8 % | 14.5 min |
| 0006, rooms | 29 % | 25 % | 74 s |
| 0007, rooms | 30 % | 21 % | 75 s |
| 0008, rooms | 39 % | 41 % | 6 s |
| 0004, a room | 16 % | photos not used | 11 s |

In 0008, few photos fit together; there, the views from the same side got better (28 % to 24 %).

A gate post seen from the front and later from behind has neither a photo nor a surface in common, and a wire fence has
no surface at all. But it stands in one place. So `upright.py` draws short pieces of the way from above, only what is between 35 cm
and 1.6 m high, and lays pieces that show the same place at another time over each other. In the merge of 0009, 0010 and 0011, the gate
was there twice, 30 cm apart, though the photos fitted to 0.3 pixels. With these ties 71 % of such things are in the same place
instead of 57 %, and the photos fit as before. If the photos or the surfaces fit worse, the ties are not used.

Where the floor is too rough for its direction to be measured dot by dot, as with paving, a plane is laid
through it in each image. In 0010 the camera was 2.8° off its description.

### From depth images to the point cloud

```mermaid
flowchart TB
    depth["depth images<br/>at most 7.5 per second"] --> slow{"turning faster<br/>than 45°/s?"}
    slow -- "yes" --> out1["left out"]
    slow -- "no" --> tsdf["1. Fuse into voxels<br/>of 2 cm (TSDF)"]
    path["corrected path"] --> tsdf
    tsdf --> mesh["surface<br/>(mesh)"]
    tsdf --> vox["2. Voxels behind the surface"]
    mesh --> layer["keep the<br/>outer layer"]
    vox --> layer --> small["drop loose pieces"] --> colour["3. Colour each dot from<br/>its best 4 photos"]
    photos["sharpest photos"] --> colour
    path --> colour
    colour --> ply[("cloud.ply")]
```

#### 0. Distances from the infrared pictures (optional)

The camera measures distances by comparing its left and right infrared picture in small patches. That leaves holes and
frayed edges. If the recording has these pictures, `stereo.py` can compare them again on the PC with
[Fast-FoundationStereo](https://huggingface.co/nvidia/c-fast-foundationstereo), a neural network by NVIDIA that has learned what rooms look
like: `--distances infrared`, or the switch in the step *Point cloud*. Compared on recordings 0002 and 0004:

| | Camera (default) | Infrared pictures |
|---|---|---|
| Pixels with a distance | 88 to 91 % | 100 % |
| Edges of table legs, bed posts, window frames | frayed | sharp |
| Stray dots more than 4 cm below the floor | about 9,000 | 850 to 1,600 |
| Scatter against the lidar at 2 to 3 m | 6 to 9 cm | 8 to 10 cm |
| Lidar to the finished cloud, median | 3.0 cm | 3.0 to 3.6 cm |
| Extra time per minute of recording | none | 2 to 3 min |

So it looks cleaner, but is not more exact; walls far away can appear doubled. Build a scan both ways and keep what you like better.
The distances are kept in `work/<recording>/infrared/`, so the second time is fast; you can delete that folder.
Merged scans always use the distances of the camera. It needs 3.3 GB of GPU memory.

#### 1. Fuse the depth images

NVBLOX divides the room into cubes of 2 cm, the *voxels*. For each depth image it goes along
the rays of the camera and writes into the voxels how far they are from the measured surface:
positive in front of it, negative behind it. The value is cut off at 4 voxels (8 cm), and what lies
deeper behind the surface stays unknown. Hence the name *truncated signed distance field* (TSDF). Each voxel keeps the weighted average over all
images that saw it, so the noise of the single images averages out. The surface is where the
distance changes its sign.

Depth from 0.2 m to 4 m is used (`--max-depth`), as the camera gets much less accurate farther away.
The live map forgets old images quickly to follow changes (maximum weight 5 per voxel). Here the
maximum is 100, so that many more images are averaged.

#### 2. Turn the surface into dots

![Left: a floor and a wall as voxels with the fused distances. Right: the outer layer of voxels behind the surface becomes dots.](docs/surface_voxels.png)

*Sketch from the side: a floor and a wall.*

Each voxel at or behind the surface is a candidate, as in the live view. That alone would give
walls several dots thick, so `dots.py` keeps only the outer layer: the voxels whose centre is
between one voxel behind and half a voxel in front of the surface. This distance is measured straight
to NVBLOX's mesh. The distance in the voxels runs along the camera ray, and seen at a flat angle it
would leave holes in the floor. Then connected pieces with less than about 200 cm² of
surface go: they are mostly noise floating in the air.

Every remaining voxel gives one dot in its centre. That is why the dots lie on an even 2 cm grid.

**Table legs and floor.** Many more camera rays pass beside a leg than hit it, so the average wipes it out, although each
depth image shows it. The floor suffers too: the camera is only 12 cm above it, and its rays skim over it for metres.
`thin.py` therefore counts for every voxel how many depth images from different places measured something there, and how many looked through it.
What at least 5 measured, and 35 % of those that would have seen it, becomes a dot, unless it is only a surface that the
cloud has already, seen inexactly. What was measured within 4 cm of the floor's height is floor. In recording 0007 this adds
about 180,000 dots of thin things and 16 m² of floor, in 9 s.

**Large areas.** The GPU only holds the part of the map around the camera, the rest waits in main memory
(`World` in `dots.py`). A depth image doesn't change anything beyond its reach, so the map is exactly the
same. The mesh is made in pieces of 4000 blocks, because NVBLOX needs about six times the memory of the
map for it.

#### 3. Colour the dots

NVBLOX can colour its map too, but leaves about a third of the surface grey. So the colours come
straight from the photos:

1. **Choose photos.** Whenever the camera has moved 12 cm or turned 6°, the sharpest image of the next
   half second. For long recordings the steps grow, so that there are at most about
   500 photos, or 40 per 2 m x 2 m that the camera was in if that is more.
2. **Find out who sees what.** Each dot is projected into each photo. It counts as seen only if its
   distance matches the surface that NVBLOX sees from there, within 3 cm + 1 %. So a chair doesn't
   print its colour onto the wall behind it.
3. **Rate them.** Sharp photos, taken from close by and from the front, are better:
   score = min(sharpness / median, 2)² · cos(viewing angle) / distance. Each dot keeps its best 4.
4. **Match the brightness.** The camera's automatic exposure makes some photos brighter than others.
   Each photo gets a factor that makes it agree with the others where they show the same dots.
5. **Blend.** The colour is the average of the 4 photos, weighted by score³, so the best one
   dominates.

The depth camera sees more than the colour camera, above all below it: near the robot the floor and the ends of
table legs are measured, but in no photo. They take the colour of the floor or leg next to them. Other dots that no photo sees take the
colour of the nearest coloured dot within 8 cm; without one, they are left out.

### Floor, walls and objects in the point cloud

`scene.py` works on the finished `cloud.ply` and the photos:

```mermaid
flowchart TB
    cloud[("cloud.ply")] --> room["1. Floor, walls, ceiling<br/>from the shape"]
    photos["sharp photos"] --> sam["2. SAM 3: which words,<br/>where, exact outline"]
    sam --> lift["3. Outline onto the dots<br/>this photo sees"]
    cloud --> lift
    depth[("depth images")] --> lift
    lift --> merge["4. Join what is the same<br/>object in several photos"] --> vote["each dot votes"] --> name["5. Qwen3-VL looks<br/>and names it"]
    box["7. Upright 3D box"]
    depth --> fill["6. Add missing parts,<br/>smooth the surfaces"]
    name --> fill --> box
    room --> box
    box --> out[("scene.json, points.bin")]
```

1. **The room.** The floor is the height where most upward-facing dots lie, close to the
   height the robot drives on. The ceiling is larger pieces with dots facing down, high above the floor. Walls are upright planes, found by trying many random ones and keeping those with the
   most dots (RANSAC). A wall must be large enough and mostly filled. Slanted ones count only if they
   are nearly complete, because walls usually stand square to each other.
2. **Objects in the photos.** [SAM 3](https://huggingface.co/facebook/sam3) gets a list of words
   and gives the exact outline of everything that fits one of them. Blurred photos are left out.
3. **From the photo to 3D.** Every dot that the photo sees and that lies inside the outline belongs to
   the object, if it is as far away as the depth camera measured there at the same moment. So what is behind a thin leg or past the
   edge of the outline doesn't get into the object.
4. **The same object in many photos** has mostly the same dots. Such finds are joined, also when the names are
   only similar (chair, stool). A dot belongs to the object if enough of the photos that see it
   agree, and the name with the best total score wins. One photo alone is not enough for an object.
5. **The name.** The detector takes the closest word of its list even if none fits. So
   [Qwen3-VL 4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), a language model that sees pictures,
   gets the best photos of each object with a red line around it and says what it is. If SAM 3 is sure
   (0.6 or more, in at least 3 photos), only a surer answer changes its word. Pieces of one
   thing are joined, and what is nothing, or seen too rarely and unsurely, is dropped.
6. **Missing parts.** What the depth images show inside the outlines of an object, but the cloud doesn't have, is
   added with the colour of the photo: table and chair legs, for example (`measured.py`). At least two photos must have measured it, few may
   look through it, and it must hang together with the object. What lies closer to a surface of the cloud than the camera is exact
   is that surface, not something new. Then dots at the edges go to the object that most similar dots around them belong
   to, and each dot moves by up to 2 cm onto the surface of its own object, so surfaces get smooth and edges stay.
   Mirrors, TVs, monitors and windows can't be measured: they are holes, or show the room in the mirror. `panes.py` closes them flat. It looks for
   the upright plane through the frame or wall at the edge of the outline on which the outlines of all photos fall onto the
   same place, and fills them there: mirrors and screens with the colours of the photo, windows with plain glass.
   A window goes into the gap that it leaves: `windows.py` takes the plane, upright or a sloping roof, on which the photos
   show the wall or frame all around the outline and nothing further back, and puts the edges where the dots end. A window
   and the balcony door beside it become two objects, pieces of one window become one, and windows in one wall get one
   plane and common heights. The glass is plain light blue with a white frame: a photo of what is outside would be a smear
   on it. A window whose gap wasn't found is only kept if at least 5 photos surely show one. In the wall of
   a window that was found, two photos (or a sure one) are enough for another if the wall has a clear hole there. What the cameras saw only through the glass (garden, house opposite,
   reflections) is removed from the cloud, from 20 cm behind the wall on. What was also seen past the glass stays, such as
   the next room behind a glass door, and what the robot drove through stays open. `cloud_nvblox.ply` keeps all dots.
7. **The box** stands upright and follows the walls, unless a turned box fits clearly better. The
   outermost 1 % of the dots are ignored.
8. **Hidden sides.** Of a cupboard seen only from the front the cloud has only the front, and the box around it is a few cm deep.
   [Boxer](https://github.com/facebookresearch/boxer) by Meta has learned how large such things are: `boxer.py` gives it
   each photo of a solid object with its outline and the dots around, and gets a whole box. A side moves outwards (never inwards, never
   up) as far as 60 % of the photos agree that it goes on, but only through space that no photo looked through and no other solid
   thing fills, and not through a wall: at most 1 m, or 2.2 m if 8 photos agree (a bed seen only from its foot end). What grows by more
   than half a metre also shows that the room goes on there, see `close_walls()`. It is a guess: what no photo shows can't be checked. With *Fit the boxes…* off you see the measured boxes.
8. **Closed rooms.** The walls that were seen are slanted by a degree or two and have gaps. `rooms.py` turns them to right
   angles, joins those less than 35 cm apart and closes the outline around what was scanned. Of outlines that fit about equally well, the one with
   the fewest corners wins: a rectangle, if it can be one. What was seen only through a window or in a mirror is no room.
   So a wall can be some 10 cm off the dots; measure on the dots, not on the walls.
   The scan also stores from where each dot was first seen: where the camera looked through there is no inner wall, so the edge
   of a table or shelf doesn't become one. A room that was never entered and shows almost no floor is left out.
9. **Boxes that fit together.** `arrange.py` knows how things stand in a home. Doubles become one object, and the doors of a
   cupboard belong to it. Pictures, mirrors, windows, doors, curtains and radiators are put flat on their wall if it is less than 40 cm away. Cupboards and
   shelves stand with their back at it. What can't be is dropped, such as a window of 10 cm or a plant outside of the rooms. The log names each one.
   A curtain ends where its colour and its full height end; a window that was taken for a part of it becomes an object of its own.
   Reflections go, too: if the photos see an object through a TV or mirror and its dots lie on or behind the glass, it is removed, and one that is
   only partly there gets a smaller box. For windows it must be 15 cm behind, as plants on the sill are real. This needs a pane that was closed flat (step 6):
   what is behind an opening that was taken for a mirror stays.
   A window whose gap was found stays exactly there, and the wall is moved to it, as its frame was measured well. If it reaches past the
   corner of the room, the corner moves too, unless the other wall has a window itself: then the window is cut. If the dots
   of the other wall end less than 75 cm before the window, the wall goes on up to it, unless photos look through there.
   A window in a sloping roof stays as it was measured: the rules know only upright walls, and a box can't be tilted.
   The boxes as they were found stay in `raw/`, and `--off` brings them back.

### Merging recordings

Every recording has its own `map` frame, which starts where the robot stood. All are level, in metres and have the
floor at height 0, so only a turn and a shift between them are unknown. `merge.py` finds them:

1. **Photos.** SIFT finds up to 1500 details per photo, and a coarse NVBLOX map (4 cm) gives their place in 3D.
   Every pair of photos with enough details in common votes for a turn and shift (RANSAC); the one that
   most pairs agree on wins.
2. **Things far away, if that finds nothing.** Outdoors, photos often share only houses and trees beyond the 5 m of the
   depth camera. Seen from two places, the directions to the same detail and the way between the places lie in one
   plane. Every path is in metres, so many such pairs of photos tell the turn and the shift, to about 20 to 50 cm.
   Posts, gates and corners then tell the exact place.
   At least five pairs have to agree; the surfaces and the check below confirm it.
3. **Shape, if the photos find nothing.** The upright surfaces seen from above are laid over each other in
   every direction. As rooms look alike, this has to fit much better than any other position.
4. **Surfaces.** ICP moves the surfaces exactly onto each other.
5. **Check.** Each photo's depth is compared with the other recording's map from the same place. Less than 35 %
   agreement is no match (55 % without matching photos). The same room gives about 70 to 85 %, different rooms about 10 %.
6. **One graph.** Each path is bent by a few cm of drift, so a turn and shift alone would double some
   walls. All paths go into one pose graph, stiff as their odometry and tied together at every pair of
   photos that sees the same. Ties that contradict the others lose their weight.

Then all depth images are fused into one voxel map, and the colours come from the photos of all recordings.

### An example

Recording 0004, a room driven through in 68 s (6 m of path):

| Step | |
|---|---|
| Scans in the pose graph | 70, moved by loop closures by 0.4 cm (median), 1.2 cm at most |
| Depth images | 955 recorded, thinned to 464; 8 of them left out because of fast turns |
| Photos | 59 of 1016 colour images |
| Result | 275,126 dots, 4.1 MB, built in 0.6 min |

### Where to find it in the code

| File in `host/envrec/` | |
|---|---|
| `bagdata.py`, `geometry.py` | read the bag, look up TF poses, choose the photos |
| `stereo.py` | distances from the infrared pictures, and where they are kept |
| `path.py` | `smooth_path()` builds graph 2 and gives the pose of every depth image, `solve_graph()` solves it |
| `refine.py` | `refine()` fits the path to the depth images and photos and measures the errors of the camera |
| `upright.py` | `Upright` finds where posts, gates and fences seen again from another side should be |
| `visual.py` | `Seen` finds the same details in several photos and tells `refine.py` how far off they are |
| `preview.py` | the rough point cloud in seconds |
| `dots.py` | `fuse()` the TSDF, `surface_voxels()` and `build()` the dots, `colorize()` the colours |
| `thin.py` | `thin_parts()` adds table legs and floor that NVBLOX averages away |
| `scene.py` | `fit_walls()` the room, `gather()` joins the objects of all photos |
| `rooms.py` | `close_walls()`: closed rooms with right angles |
| `arrange.py` | `arrange()` fits the boxes to each other and to the walls, `upright_box()` |
| `measured.py` | `Measured` compares dots with the depth images, `missing()` adds parts, `smooth()` the surfaces |
| `panes.py` | `close_panes()` fills mirrors, screens and windows |
| `windows.py` | `gap()`: where a window ends, `line_up()`: windows of one wall, `behind()`: the dots that were only seen through one |
| `boxer.py` | `fill_in()`: how large the objects are where no photo shows them |
| `objects.py` | `Finder`: SAM 3 and the `WORDS` it looks for |
| `models.py` | the folder of a model in `work/.cache`, so that no start needs internet; downloads it on the first run |
| `names.py` | `Namer`: the question to the vision language model, `SAME` for words that mean the same |
| `merge.py` | `match()` two recordings, `bend()` the common pose graph, `Merged` reads like a single recording |
| `export.py`, `robot.py` | write `cloud.ply`, download and upload |

## Files

```
.devcontainer/          robot container (ROS 2 Humble): rosbag2 mcap, topic_tools
entrypoint.sh           one recording per container start
src/env_reconstruction  scan_monitor: rates, resolution, size, disk guard; writes recording.json.
                        infrared_pairs: passes on infrared pictures of the same moment
recordings/             bags (not in git)
models/                 uploaded models (not in git)
host/                   PC pipeline: Dockerfile (CUDA 12.8, nvblox_torch 0.0.10),
                        envrec.sh, envrec/ (bagdata, stereo, path, refine, visual, upright, preview, dots, thin, scene, rooms, arrange, measured, panes, windows, boxer, objects, models, names, export, robot, gui);
                        envrec/web/: page of the GUI. web/scans/ and robot.css are copies of feature_manager's,
                        view.html is its 3D Scans tab
docs/                   figures of this README and the script that draws them
```

The feature manager's side (the 3D Scans tab and the `/api/reconstruction` endpoints) lives in
`feature_manager`: `feature_manager/reconstruction.py` and `web/scans/` (`points.js` draws the
point clouds, `insight.js` the object boxes and the cut box, `furniture.js` the example models, `orbit.js` the Orbit controls, `plan.js` the floor plan). The folders it serves are
set under `reconstruction:` in `features.yml`.

## Limits

- The model shows the scene as it was. People or doors that moved during the scan become
  blurry ghosts.
- What the depth camera never saw or can't measure is missing: behind furniture,
  black surfaces, anything beyond 4 m. Mirrors, screens and windows are closed only if they were found as objects and their outlines
  from several photos agree; their surface is a guess from the photos, not measured. Behind a window that wasn't found or closed, the dots stay. Edges seen only briefly from far away look frayed.
- The camera sits 12 cm above the floor, pitched 15° up. Table tops and anything high up were
  seen only from below.
- Objects are guesses: some are missed, named wrongly or found twice, and the hidden sides of a box
  are a guess of Boxer, or missing if it wasn't sure: then the box is smaller than the real thing. Beds and sofas get a rough box.
- Wall lengths on the floor plan are those of the scanned part, in steps of 4 cm. Slanted or round walls
  become steps, and at ragged ends of the scan (windows, dashed edges) the outline is only a guess.
- A recording cut off by a power loss has no `metadata.yaml` and is listed as *not closed*. The
  pipeline cannot read it as it is; the data up to the last ~1.5 s is in the mcap file, though.

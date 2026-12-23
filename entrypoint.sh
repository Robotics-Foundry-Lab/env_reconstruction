#!/bin/bash
# Records a 3D scan while the container runs: everything the Navigation container's SLAM and NVBLOX
# use, so both can be run again later on the PC (camera images, lidar, wheel odometry, IMU, TF,
# and the results of the live SLAM to compare with). Each start
# makes a new numbered recording in recordings/<NNNN>_<date>/ (the Jetson has no working RTC, so
# dates alone do not sort). Stopping the container closes the bag. The PC pipeline in host/
# turns a recording into a Gaussian splat model, see README.md.
set -eo pipefail

source /opt/ros/humble/setup.bash
# The package (only the Python monitor) builds in seconds: build it on the first start
if [ ! -f /workspace/install/setup.bash ]; then (cd /workspace && ./build.sh); fi
source /workspace/install/setup.bash

REC_ROOT="${REC_ROOT:-/workspace/recordings}"
MIN_FREE_GB="${MIN_FREE_GB:-10}"
mkdir -p "$REC_ROOT"

free_gb=$(df -BG --output=avail "$REC_ROOT" | tail -1 | tr -dc 0-9)
if (( free_gb < MIN_FREE_GB )); then
    echo "ERROR: only ${free_gb} GB free on the disk (need ${MIN_FREE_GB} GB): not recording." \
         "Delete old recordings in the 3D Scans tab."
    exit 1
fi

last=$(ls -1 "$REC_ROOT" | grep -E '^[0-9]{4}_' | sort | tail -1 | cut -c1-4 || true)
REC_ID="$(printf '%04d' $((10#${last:-0} + 1)))_$(date +%Y%m%d-%H%M%S)"
REC_DIR="$REC_ROOT/$REC_ID"
mkdir -p "$REC_DIR"

# recording.json: what the web UI lists next to the bag
rec_info() {
    python3 - "$REC_DIR/recording.json" "$@" <<'PY'
import json, sys, datetime
path, key, value = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    info = json.load(open(path))
except (OSError, ValueError):
    info = {}
info[key] = datetime.datetime.now().isoformat(timespec='seconds') if value == 'now' else value
json.dump(info, open(path, 'w'), indent=1)
PY
}
rec_info id "$REC_ID"
rec_info started now
rec_info boot "$(cut -c1-8 /proc/sys/kernel/random/boot_id)"

DEPTH_RATE="${DEPTH_RATE:-15}"              # NVBLOX integrates 15 depth images per second
RECORD_STEREO="${RECORD_STEREO:-true}"    # infrared stereo images: only needed to rerun visual SLAM
# Depth: the RealSense splitter's output has only the frames with the IR emitter on (the others
# are for VSLAM and have no usable depth), about 30 per second. Throttled here to DEPTH_RATE and
# recorded raw: compressedDepth would cost the camera process a PNG encoding of every frame.
DEPTH_IN=/camera0/realsense_splitter_node/output/depth
DEPTH_OUT=/env_reconstruction/depth
TOPICS=(
    /camera0/color/image_raw/compressed /camera0/color/camera_info
    "$DEPTH_OUT" /camera0/depth/camera_info
    # slam_toolbox (lidar) and the EKF (wheels, gyro, visual SLAM)
    /scan /odom_wheel /camera0/gyro/sample /camera0/accel/sample
    /visual_slam/tracking/odometry
    # what the live SLAM made of it
    /tf /tf_static /odometry/filtered
    # its whole trajectory with all loop closures applied (scan_monitor.py)
    /env_reconstruction/slam_trajectory
)
# Emitter-off stereo pairs for visual SLAM, 640x480 at 30 Hz: about 18 MB/s, more than half the bag
if [ "$RECORD_STEREO" = "true" ]; then
    TOPICS+=(
        /camera0/realsense_splitter_node/output/infra_1 /camera0/infra1/camera_info
        /camera0/realsense_splitter_node/output/infra_2 /camera0/infra2/camera_info
    )
fi
echo "Recording ${REC_ID}: ${TOPICS[*]}"

# The topics may appear later (Navigation still starting): ros2 bag polls for them.
# Images are compressed already, so no bag compression. A 50 MB write cache (~1.5 s of data)
# bounds the loss on a power cut; the mcap then lacks its index, the PC pipeline reads it anyway.
# The throttle passes an image once 1/rate has gone by. At exactly 1/15 s, timing jitter would make it
# skip to the next image (10 Hz instead of 15), so it gets a slightly higher rate.
THROTTLE=$(python3 -c "print(float('$DEPTH_RATE') * 1.25)")
/opt/ros/humble/lib/topic_tools/throttle messages "$DEPTH_IN" "$THROTTLE" "$DEPTH_OUT" &
THROTTLE_PID=$!
ros2 bag record -o "$REC_DIR/bag" -s mcap --max-cache-size 50000000 --polling-interval 500 \
    "${TOPICS[@]}" &
BAG_PID=$!
# Started directly, not through `ros2 run`, so the signals below reach the Python process
/workspace/install/lib/env_reconstruction/scan_monitor --ros-args -p recording_dir:="$REC_DIR" \
    -p min_free_gb:="$MIN_FREE_GB" -p depth_topic:="$DEPTH_OUT" &
MON_PID=$!

stopping=""
stop() {
    stopping=1
    echo "Stopping the recording $REC_ID"
}
trap stop TERM INT

set +e
# Until docker stop (trap), the monitor stops it (disk full) or the recorder dies
while [ -z "$stopping" ] && kill -0 "$BAG_PID" 2>/dev/null && kill -0 "$MON_PID" 2>/dev/null; do
    wait -n "$BAG_PID" "$MON_PID"
done
# SIGINT lets ros2 bag write the mcap index and metadata.yaml
kill -INT "$BAG_PID" 2>/dev/null
for _ in $(seq 250); do kill -0 "$BAG_PID" 2>/dev/null || break; sleep 0.1; done
kill -0 "$BAG_PID" 2>/dev/null && echo "WARNING: the recorder did not close the bag in time"
kill -INT "$MON_PID" "$THROTTLE_PID" 2>/dev/null
for _ in $(seq 30); do kill -0 "$MON_PID" 2>/dev/null || break; sleep 0.1; done
kill -KILL "$MON_PID" "$THROTTLE_PID" 2>/dev/null
rec_info ended now
# What really arrived: a topic without messages means a sensor or node was not running
python3 - "$REC_DIR" "${TOPICS[@]}" <<'PY' || true
import json, sys, yaml
folder, topics = sys.argv[1], sys.argv[2:]
info = yaml.safe_load(open(f'{folder}/bag/metadata.yaml'))['rosbag2_bagfile_information']
seconds = max(info['duration']['nanoseconds'] / 1e9, 1e-3)
count = {t['topic_metadata']['name']: t['message_count'] for t in info['topics_with_message_count']}
print(f'Recorded in {seconds:.0f} s:')
for t in topics:
    print(f'  {count.get(t, 0):7d}  {count.get(t, 0) / seconds:6.1f} Hz  {t}')
missing = [t for t in topics if not count.get(t)]
if missing:
    print('WARNING: nothing was recorded from: ' + ' '.join(missing))
path = f'{folder}/recording.json'
rec = json.load(open(path))
rec['missing_topics'] = missing
json.dump(rec, open(path, 'w'), indent=1)
PY
echo "Recording $REC_ID ended: $(du -sh "$REC_DIR" | cut -f1)"
sync -f "$REC_DIR" 2>/dev/null

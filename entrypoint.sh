#!/bin/bash
# Records a 3D scan while the container runs: compressed RealSense color images, raw depth images
# (5 Hz, emitter-on frames only) and TF, from the Navigation container. Each start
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

DEPTH_RATE="${DEPTH_RATE:-5}"
# Depth: the RealSense splitter's output has only the frames with the IR emitter on (the others
# are for VSLAM and have no usable depth). Throttled here to DEPTH_RATE and recorded raw: the
# pipeline needs depth only for a few keyframes per second, and compressedDepth would cost the
# camera process a PNG encoding of every frame at 60 Hz.
DEPTH_IN=/camera0/realsense_splitter_node/output/depth
DEPTH_OUT=/env_reconstruction/depth
TOPICS=(
    /camera0/color/image_raw/compressed /camera0/color/camera_info
    "$DEPTH_OUT" /camera0/depth/camera_info
    /tf /tf_static
    /odometry/filtered
)
echo "Recording ${REC_ID}: ${TOPICS[*]}"

# The topics may appear later (Navigation still starting): ros2 bag polls for them.
# Images are compressed already, so no bag compression. A 10 MB write cache (~1.5 s of data)
# bounds the loss on a power cut; the mcap then lacks its index, the PC pipeline reads it anyway.
/opt/ros/humble/lib/topic_tools/throttle messages "$DEPTH_IN" "$DEPTH_RATE" "$DEPTH_OUT" &
THROTTLE_PID=$!
ros2 bag record -o "$REC_DIR/bag" -s mcap --max-cache-size 10000000 --polling-interval 500 \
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
echo "Recording $REC_ID ended: $(du -sh "$REC_DIR" | cut -f1)"
sync -f "$REC_DIR" 2>/dev/null

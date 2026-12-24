#!/bin/bash
# NVBLOX dots (3D point clouds) from recordings of the robot's Environment Recording feature.
#   ./envrec.sh setup                                   build the Docker image (once, ~10 min)
#   ./envrec.sh list  --robot ROBOT:8080                recordings on the robot
#   ./envrec.sh build --robot ROBOT:8080 --recording ID download, build, upload (a few min)
#   ./envrec.sh analyse --robot ROBOT:8080 --recording ID  floor, walls, objects of a built model
#   ./envrec.sh gui   [--robot ROBOT:8080]              all steps in the browser, edit the objects
#   ./envrec.sh build --help                            all options
#   ./envrec.sh update --robot ROBOT:8080               get the newest pipeline from the robot
set -e
cd "$(dirname "$0")"
# work/ belongs to you, also with sudo or after the switch of the group below
export HOST_UID=${HOST_UID:-${SUDO_UID:-$(id -u)}} HOST_GID=${HOST_GID:-${SUDO_GID:-$(id -g)}}
mkdir -p work   # before any container starts, or Docker creates it as root

# Added to the docker group, but not logged in again since: switch to the group for this run
if [ -z "$ENVREC_GROUP" ] && [ -S /var/run/docker.sock ] && [ ! -w /var/run/docker.sock ] \
    && command -v sg >/dev/null && getent group docker | cut -d: -f4 | tr , '\n' | grep -qx "$(id -un)"; then
  export ENVREC_GROUP=1
  exec sg docker -c "$(printf '%q ' "./$(basename "$0")" "$@")"
fi

case "$1" in
  setup)
    docker compose build
    docker compose run --rm --entrypoint python envrec -c \
      "import torch, nvblox_torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT VISIBLE (NVIDIA Container Toolkit?)'); print('nvblox_torch', nvblox_torch.__version__)"
    ;;
  update)
    [ "$2" = "--robot" ] && [ -n "$3" ] || { echo "usage: $0 update --robot ROBOT:8080"; exit 1; }
    curl -fL "http://${3#http://}/api/reconstruction/pipeline.tar.gz" | tar xz --strip-components=1
    echo "Updated. Run ./envrec.sh setup if the Dockerfile changed."
    ;;
  ""|-h|--help)
    sed -n '2,10p' "$0"
    ;;
  *)
    docker compose run --rm envrec "$@"
    ;;
esac

#!/bin/bash
# Gaussian splat models from recordings of the robot's Environment Reconstruction feature.
#   ./envrec.sh setup                                   build the Docker image (once, ~20 min)
#   ./envrec.sh list  --robot ROBOT:8080                recordings on the robot
#   ./envrec.sh build --robot ROBOT:8080 --recording ID download, build, upload (~45 min)
#   ./envrec.sh build --help                            all options
#   ./envrec.sh update --robot ROBOT:8080               get the newest pipeline from the robot
set -e
cd "$(dirname "$0")"
export HOST_UID=$(id -u) HOST_GID=$(id -g)
mkdir -p work   # before any container starts, or Docker creates it as root

case "$1" in
  setup)
    docker compose build
    docker compose run --rm --entrypoint python envrec -c \
      "import torch, gsplat; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT VISIBLE (NVIDIA Container Toolkit?)'); print('gsplat', gsplat.__version__)"
    ;;
  update)
    [ "$2" = "--robot" ] && [ -n "$3" ] || { echo "usage: $0 update --robot ROBOT:8080"; exit 1; }
    curl -fL "http://${3#http://}/api/reconstruction/pipeline.tar.gz" | tar xz --strip-components=1
    echo "Updated. Run ./envrec.sh setup if the Dockerfile changed."
    ;;
  ""|-h|--help)
    sed -n '2,8p' "$0"
    ;;
  *)
    docker compose run --rm envrec "$@"
    ;;
esac

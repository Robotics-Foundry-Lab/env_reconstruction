#!/bin/bash
# NVBLOX dots (3D point clouds) from recordings of the robot's Environment Recording feature.
#   ./envrec.sh setup                                   build the Docker image (once, ~10 min)
#   ./envrec.sh login                                   Hugging Face token for SAM 3 (once)
#   ./envrec.sh list  --robot ROBOT:8080                recordings on the robot
#   ./envrec.sh build --robot ROBOT:8080 --recording ID download, build, upload (a few min)
#   ./envrec.sh preview --recording ID                  a rough point cloud in seconds
#   ./envrec.sh analyse --robot ROBOT:8080 --recording ID  floor, walls, objects of a built model
#   ./envrec.sh arrange --recording ID                  fit walls and boxes together again (seconds),
#                                                       --off: boxes as they were found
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
  login)
    # SAM 3 is only for accounts that Meta has approved: https://huggingface.co/facebook/sam3
    echo "Create a token with \"Read access to contents of all public gated repos you can access\" (or of"
    echo "type Read) at https://huggingface.co/settings/tokens and paste it here. It is not shown."
    IFS= read -rsp "Token: " TOKEN; echo
    TOKEN=${TOKEN//[[:space:]]/}
    # through a pipe, so that it doesn't show in the list of processes
    CODE=$(printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" | curl -sL -K - -o /dev/null \
      -w '%{http_code}' https://huggingface.co/facebook/sam3/resolve/main/config.json) || true
    case "$CODE" in
      200) ;;
      401) echo "Hugging Face doesn't know this token. Nothing was saved."; exit 1 ;;
      403) echo "The token is valid, but may not read SAM 3: is the account approved, and does the token"
           echo "include access to gated repos? Nothing was saved."; exit 1 ;;
      *) echo "No answer from Hugging Face ($CODE). Nothing was saved."; exit 1 ;;
    esac
    mkdir -p work/.cache/huggingface
    (umask 077; rm -f work/.cache/huggingface/token; printf %s "$TOKEN" > work/.cache/huggingface/token)
    echo "Access to SAM 3 works. The token is in work/.cache/huggingface/token, readable only for you."
    ;;
  update)
    [ "$2" = "--robot" ] && [ -n "$3" ] || { echo "usage: $0 update --robot ROBOT:8080"; exit 1; }
    curl -fL "http://${3#http://}/api/reconstruction/pipeline.tar.gz" | tar xz --strip-components=1
    echo "Updated. Run ./envrec.sh setup if the Dockerfile changed."
    ;;
  ""|-h|--help)
    sed -n '2,13p' "$0"
    ;;
  *)
    docker compose run --rm envrec "$@"
    ;;
esac

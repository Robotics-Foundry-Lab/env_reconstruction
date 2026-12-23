"""envrec: NVBLOX dots from a recording of Environment Reconstruction.

  envrec list   --robot 192.168.1.50:8080
  envrec build  --robot 192.168.1.50:8080 --recording 0003_20261222-201500 [--name "Kitchen"]
  envrec build  --bag 0003/bag --name Kitchen --no-upload   (a bag copied to work/0003/bag)
  envrec upload --robot 192.168.1.50:8080 --recording 0003_20261222-201500

Work folder per recording:
  work/<recording>/bag/            the downloaded recording (not downloaded twice)
  work/<recording>/model_nvblox/   cloud.ply (point cloud), trajectory.json (smooth path) and for
                                   the web UI scene.ply, scene.sog, preview.jpg, meta.json
"""

import argparse
import datetime
import json
import logging
import os
from pathlib import Path
import re
import sys
import time

LOG = logging.getLogger('envrec')
MODEL = 'model_nvblox'


def model_name(rec_id: str) -> str:
    m = re.match(r'^(\d{4})_(\d{4})(\d{2})(\d{2})', rec_id)
    return f'Scan {m.group(1)} {m.group(2)}-{m.group(3)}-{m.group(4)}' if m else rec_id[:60]


def cmd_list(args):
    from .robot import Robot
    state = Robot(args.robot).state()
    print(f'{"recording":28} {"state":11} {"duration":>9} {"size":>9}  models')
    for r in state['recordings']:
        dur = f'{r["duration"]:.0f} s' if r.get('duration') else ''
        print(f'{r["id"]:28} {r["state"]:11} {dur:>9} {r["size"] / 1e9:7.2f} GB  '
              f'{", ".join(r.get("models") or [])}')
    if state['models']:
        print('\nModels on the robot: ' + ', '.join(m['name'] for m in state['models']))


def cmd_build(args):
    work = Path(args.work)
    if args.bag:
        bag = Path(args.bag)
        rec_id = args.recording or bag.resolve().parent.name
    elif args.recording and args.robot:
        rec_id = args.recording
        bag = work / rec_id / 'bag'
    else:
        raise SystemExit('build needs --robot and --recording, or --bag')
    root, t0 = work / rec_id, time.time()
    root.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(root / 'envrec.log'))
    if not args.bag:
        from .robot import Robot
        Robot(args.robot).download(rec_id, root)

    import torch
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU visible in the container (NVIDIA Container Toolkit?)')
    import numpy as np
    from .dots import build
    from .export import to_web
    model = root / MODEL
    LOG.info('== NVBLOX on %s', torch.cuda.get_device_name(0))
    result = build(bag, model, voxel=args.voxel, max_depth=args.max_depth)
    web = to_web(model / 'scene.ply', model)
    p = result['points']
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    (model / 'meta.json').write_text(json.dumps({
        'name': args.name or model_name(rec_id),
        'recording': rec_id,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'splats': len(p),
        'frame': result['frame'],
        'bounds': {'min': np.round(lo, 2).tolist(), 'max': np.round(hi, 2).tolist()},
        'floor_z': 0.0,
        'web_file': web.name if web else 'scene.ply',
        'method': 'nvblox',
        'poses': 'robot SLAM, loops closed' if result['loops'] else 'robot SLAM, live',
        'images': len(result['cameras']),
        'depth_images': result['depth_images'],
        'voxel': args.voxel,
        'train_minutes': round(result['minutes'], 1),
        # camera positions and viewing directions in recording order, for "Fly camera path"
        'path': [[*np.round(T[:3, 3], 3).tolist(), *np.round(T[:3, 2], 3).tolist()]
                 for T in result['cameras']],
    }))
    if not args.no_upload:
        upload(args, rec_id, model)
    LOG.info('Done in %.1f min: %s', (time.time() - t0) / 60, model)


def upload(args, rec_id: str, model: Path):
    from .robot import Robot
    if not args.robot:
        LOG.info('No --robot: not uploading')
        return
    meta = json.loads((model / 'meta.json').read_text())
    if args.name:
        meta['name'] = args.name
        (model / 'meta.json').write_text(json.dumps(meta))
    splat = meta.get('web_file', 'scene.ply')
    files = [splat] + (['preview.jpg'] if (model / 'preview.jpg').exists() else [])
    # meta.json last: the web UI lists a model only once it is complete
    Robot(args.robot).upload(meta['name'], model, files + ['meta.json'])
    LOG.info('Uploaded "%s": open the 3D Scans tab on the robot', meta['name'])


def cmd_upload(args):
    upload(args, args.recording, Path(args.work) / args.recording / MODEL)


def main(argv=None):
    p = argparse.ArgumentParser(prog='envrec', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    lp = sub.add_parser('list', help='recordings and models on the robot')
    lp.add_argument('--robot', required=True, help='address of the robot, e.g. 192.168.1.50:8080')
    bp = sub.add_parser('build', help='download, build the dots and upload them')
    bp.add_argument('--robot', help='address of the robot, e.g. 192.168.1.50:8080')
    bp.add_argument('--recording', help='recording id from the 3D Scans tab / list')
    bp.add_argument('--bag', help='a local bag folder instead of downloading, relative to work/')
    bp.add_argument('--name', help='model name in the web UI (default: Scan <number> <date>)')
    bp.add_argument('--voxel', type=float, default=0.02,
                    help='distance between dots in m (default 0.02; the live map has 0.05)')
    bp.add_argument('--max-depth', type=float, default=4.0,
                    help='ignore depth beyond this distance in m (default 4)')
    bp.add_argument('--no-upload', action='store_true')
    up = sub.add_parser('upload', help='upload a built model again')
    up.add_argument('--robot', required=True)
    up.add_argument('--recording', required=True)
    up.add_argument('--name')
    for sp in (lp, bp, up):
        sp.add_argument('--work', default=os.environ.get('ENVREC_WORK', 'work'),
                        help='work folder (default: work/ next to envrec.sh)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', stream=sys.stdout)
    {'list': cmd_list, 'build': cmd_build, 'upload': cmd_upload}[args.cmd](args)


if __name__ == '__main__':
    main()

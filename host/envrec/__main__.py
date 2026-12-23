"""envrec: build a Gaussian splat model from a recording of Environment Reconstruction.

  envrec list   --robot 192.168.1.50:8080
  envrec build  --robot 192.168.1.50:8080 --recording 0003_20261222-201500 [--name "Kitchen"]
  envrec build  --bag 0003/bag --name Kitchen --no-upload   (a bag copied to work/0003/bag)
  envrec build  ... --method fusion      solid surface from the depth images, in minutes
  envrec build  ... --method cloud       coloured point cloud on a path with loop closures
  envrec upload --robot 192.168.1.50:8080 --recording 0003_20261222-201500

Work folder per recording (resumable, finished steps are skipped; --redo STEP repeats one):
  work/<recording>/bag/       the downloaded recording
  work/<recording>/dataset/   keyframes, registered depth, poses       (steps: extract, poses)
  work/<recording>/model/     scene.ply, scene.sog, preview.jpg, meta.json   (step: train)
  work/<recording>/model_fusion/   the same files from --method fusion  (no poses step)
  work/<recording>/model_cloud/    the same, plus cloud.ply and trajectory.json (--method cloud)
"""

import argparse
import datetime
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time

LOG = logging.getLogger('envrec')
STEPS = ('download', 'extract', 'poses', 'train')


def model_name(rec_id: str) -> str:
    m = re.match(r'^(\d{4})_(\d{4})(\d{2})(\d{2})', rec_id)
    return f'Scan {m.group(1)} {m.group(2)}-{m.group(3)}-{m.group(4)}' if m else rec_id[:60]


def model_dir(root: Path, method: str) -> Path:
    return root / ('model' if method == 'splats' else f'model_{method}')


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
        root = work / rec_id
    else:
        if not args.recording or not args.robot:
            raise SystemExit('build needs --robot and --recording, or --bag')
        rec_id = args.recording
        root = work / rec_id
        bag = root / 'bag'
    trained = args.method == 'splats'
    dataset, model = root / 'dataset', model_dir(root, args.method)
    redo = set(args.redo or [])
    if 'extract' in redo:
        redo |= {'poses', 'train'}
    if 'poses' in redo:
        redo.add('train')
    root.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(root / 'envrec.log'))
    t0 = time.time()

    if not args.bag:
        from .robot import Robot
        Robot(args.robot).download(rec_id, root)

    if 'extract' in redo and dataset.exists():
        shutil.rmtree(dataset)
    if not (dataset / 'frames.json').exists():
        from .bagdata import Extractor
        LOG.info('== Keyframes from %s', bag)
        Extractor(bag, dataset, min_move=args.min_move, min_turn_deg=args.min_turn,
                  max_frames=args.max_frames).run()

    if trained and ('poses' in redo or not (dataset / 'poses.json').exists()):
        from .sfm import estimate_poses
        LOG.info('== Camera poses (%s)', args.poses)
        estimate_poses(dataset, mode=args.poses)

    if 'train' in redo or not (model / 'scene.ply').exists():
        if not trained:
            build_from_depth(args, rec_id, bag, dataset, model)
        else:
            train(args, rec_id, dataset, model)

    if not args.no_upload:
        upload(args, rec_id, model)
    LOG.info('Done in %d min: %s', (time.time() - t0) / 60, model)


def train(args, rec_id: str, dataset: Path, model: Path):
    import numpy as np
    import torch
    from .export import clean, to_web, write_ply
    from .train import Dataset, Trainer

    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU visible in the container (NVIDIA Container Toolkit?)')
    LOG.info('== Training on %s', torch.cuda.get_device_name(0))
    model.mkdir(parents=True, exist_ok=True)
    data = Dataset(dataset, downscale=args.downscale)
    trainer = Trainer(data, dataset, steps=args.steps, max_splats=args.max_splats,
                      depth_weight=args.depth_weight)
    trainer.train()
    stats = trainer.evaluate()
    trainer.preview(model / 'preview.jpg')
    splats = clean(trainer.splats(), *trainer.bounds)
    write_ply(model / 'scene.ply', splats)
    web = to_web(model / 'scene.ply', model)
    write_meta(args, rec_id, dataset, model, web, splats['means'], data.c2w, {
        'poses': data.pose_source,
        'images': len(data.frames),
        'steps': args.steps,
        'train_minutes': round(trainer.train_time / 60, 1),
        **stats,
    })
    del trainer
    torch.cuda.empty_cache()


def build_from_depth(args, rec_id: str, bag: Path, dataset: Path, model: Path):
    import torch
    from .export import to_web

    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU visible in the container (NVIDIA Container Toolkit?)')
    if args.method == 'cloud':
        from .cloud import build
        source = 'offline SLAM'
    else:
        from .fuse import fuse as build
        source = 'robot + depth alignment'
    LOG.info('== Method %s on %s', args.method, torch.cuda.get_device_name(0))
    result = build(bag, dataset, model, voxel=args.voxel, max_splats=args.max_splats)
    web = to_web(model / 'scene.ply', model)
    write_meta(args, rec_id, dataset, model, web, result['splats']['means'], result['poses'], {
        'method': args.method,
        'poses': source,
        'images': len(result['poses']),
        'depth_images': result['depth_images'],
        'voxel': round(result['voxel'], 4),
        'train_minutes': round(result['minutes'], 1),
    })


def write_meta(args, rec_id: str, dataset: Path, model: Path, web, means, cameras, details: dict):
    import numpy as np
    lo, hi = np.percentile(means, 1, axis=0), np.percentile(means, 99, axis=0)
    path = [[*np.round(T[:3, 3], 3).tolist(), *np.round(T[:3, 2], 3).tolist()] for T in cameras]
    default = model_name(rec_id) + ('' if args.method == 'splats' else f' {args.method}')
    meta = {
        'name': args.name or default,
        'recording': rec_id,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'splats': int(len(means)),
        'frame': json.loads((dataset / 'frames.json').read_text())['fixed_frame'],
        'bounds': {'min': np.round(lo, 2).tolist(), 'max': np.round(hi, 2).tolist()},
        'floor_z': 0.0,
        'web_file': web.name if web else 'scene.ply',
        **details,
        # camera positions and viewing directions in recording order, for "Fly camera path"
        'path': path,
    }
    (model / 'meta.json').write_text(json.dumps(meta))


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
    upload(args, args.recording, model_dir(Path(args.work) / args.recording, args.method))


def main(argv=None):
    p = argparse.ArgumentParser(prog='envrec', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    lp = sub.add_parser('list', help='recordings and models on the robot')
    lp.add_argument('--robot', required=True, help='address of the robot, e.g. 192.168.1.50:8080')
    bp = sub.add_parser('build', help='download, reconstruct, train and upload')
    bp.add_argument('--robot', help='address of the robot, e.g. 192.168.1.50:8080')
    bp.add_argument('--recording', help='recording id from the 3D Scans tab / list')
    bp.add_argument('--bag', help='a local bag folder instead of downloading, relative to work/')
    bp.add_argument('--name', help='model name in the web UI (default: Scan <number> <date>)')
    bp.add_argument('--steps', type=int, default=30000, help='training steps (default 30000)')
    bp.add_argument('--max-splats', type=int, default=1_000_000,
                    help='splat budget (default 1M; ~16 MB in the browser, fits 8 GB GPUs)')
    bp.add_argument('--downscale', type=int, default=1, help='train on images / N (2 = faster)')
    bp.add_argument('--depth-weight', type=float, default=0.1, help='0 ignores the depth images')
    bp.add_argument('--poses', choices=('sfm', 'robot'), default='sfm',
                    help='sfm: refine with COLMAP (default); robot: recorded poses only')
    bp.add_argument('--max-frames', type=int, default=500, help='keyframe budget (default 500)')
    bp.add_argument('--min-move', type=float, default=0.12, help='m between keyframes')
    bp.add_argument('--min-turn', type=float, default=6.0, help='degrees between keyframes')
    bp.add_argument('--redo', nargs='*', choices=STEPS[1:], help='repeat steps (and the later ones)')
    bp.add_argument('--no-upload', action='store_true')
    up = sub.add_parser('upload', help='upload a built model again')
    up.add_argument('--robot', required=True)
    up.add_argument('--recording', required=True)
    up.add_argument('--name')
    bp.add_argument('--voxel', type=float, default=0.01,
                    help='fusion, cloud: finest resolution in m (coarser if --max-splats is hit)')
    for sp in (bp, up):
        sp.add_argument('--method', choices=('splats', 'fusion', 'cloud'), default='splats',
                        help='splats: photorealistic, needs many sharp photos (default); '
                             'fusion: solid surface from the depth images, in minutes; '
                             'cloud: only the measured points, on a loop closed path')
    for sp in (lp, bp, up):
        sp.add_argument('--work', default=os.environ.get('ENVREC_WORK', 'work'),
                        help='work folder (default: work/ next to envrec.sh)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', stream=sys.stdout)
    {'list': cmd_list, 'build': cmd_build, 'upload': cmd_upload}[args.cmd](args)


if __name__ == '__main__':
    main()

"""envrec: NVBLOX dots from a recording of Environment Recording.

  envrec list   --robot 192.168.1.50:8080
  envrec build  --robot 192.168.1.50:8080 --recording 0003_20261222-201500 [--name "Kitchen"]
  envrec build  --bag 0003/bag --name Kitchen --no-upload   (a bag copied to work/0003/bag)
  envrec analyse --robot 192.168.1.50:8080 --recording 0003_20261222-201500   (floor, walls,
                                                objects of a model that was built before)
  envrec upload --robot 192.168.1.50:8080 --recording 0003_20261222-201500
  envrec gui    [--robot 192.168.1.50:8080]   (all of this in the browser, and editing the objects)

Work folder per recording:
  work/<recording>/bag/            the downloaded recording (not downloaded twice)
  work/<recording>/model_nvblox/   cloud.ply (the point cloud, also for the web UI),
                                   trajectory.json (smooth path), preview.jpg, meta.json,
                                   scene.json, points.bin and photo_*.jpg
                                   (floor, walls, objects and photos of them),
                                   path.json (the path before and after the correction, for the GUI)
  work/<recording>/steps/          what the analysis found in each photo, for the GUI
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


def cmd_download(args):
    from .robot import Robot
    root = Path(args.work) / args.recording
    root.mkdir(parents=True, exist_ok=True)
    Robot(args.robot).download(args.recording, root)


def cmd_path(args):
    from .bagdata import Recording
    from .path import camera_path, save_path
    root = Path(args.work) / args.recording
    save_path(root / MODEL / 'path.json', *camera_path(Recording(root / 'bag')))


def cmd_gui(args):
    from .gui import serve
    serve(Path(args.work), args.robot, args.host, args.port)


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
    from . import scene
    from .dots import build
    model = root / MODEL
    LOG.info('== NVBLOX on %s', torch.cuda.get_device_name(0))
    result = build(bag, model, voxel=args.voxel, max_depth=args.max_depth)
    p = result['points']
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    (model / 'meta.json').write_text(json.dumps({
        'name': args.name or model_name(rec_id),
        'recording': rec_id,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'points': len(p),
        'frame': result['frame'],
        'bounds': {'min': np.round(lo, 2).tolist(), 'max': np.round(hi, 2).tolist()},
        'floor_z': 0.0,
        'web_file': 'cloud.ply',
        'method': 'nvblox',
        'poses': 'robot SLAM, loops closed' if result['loops'] else 'robot SLAM, live',
        'images': len(result['cameras']),
        'depth_images': result['depth_images'],
        'voxel': args.voxel,
        'max_depth': args.max_depth,
        'build_minutes': round(result['minutes'], 1),
        # camera positions and viewing directions in recording order, for "Fly camera path"
        'path': [[*np.round(T[:3, 3], 3).tolist(), *np.round(T[:3, 2], 3).tolist()]
                 for T in result['cameras']],
    }))
    scene.clear(model)  # of an earlier build, it doesn't fit the new dots
    if not args.no_scene:
        torch.cuda.empty_cache()  # NVBLOX is done, the object detector needs the memory
        analyse(args, bag, model)
    if not args.no_upload:
        upload(args, rec_id, model)
    LOG.info('Done in %.1f min: %s', (time.time() - t0) / 60, model)


def analyse(args, bag: Path, model: Path):
    from . import scene
    LOG.info('== Scene: floor, walls and objects')
    try:
        scene.run(bag, model, args.objects.split(',') if args.objects else None, not args.no_objects,
                  not args.no_names)
    except Exception:
        scene.clear(model)
        if args.cmd == 'analyse':
            raise
        LOG.exception('The scene analysis failed. The model itself is fine')


def cmd_analyse(args):
    root = Path(args.work) / args.recording
    if not (root / MODEL / 'cloud.ply').exists():
        raise SystemExit(f'{root / MODEL} has no model: run build first')
    analyse(args, Path(args.bag) if args.bag else root / 'bag', root / MODEL)
    upload(args, args.recording, root / MODEL)


def upload(args, rec_id: str, model: Path):
    from .robot import Robot
    from .scene import scene_files
    if not args.robot:
        LOG.info('No --robot: not uploading')
        return
    meta = json.loads((model / 'meta.json').read_text())
    if args.name:
        meta['name'] = args.name
        (model / 'meta.json').write_text(json.dumps(meta))
    files = [meta.get('web_file', 'cloud.ply')]
    if (model / 'preview.jpg').exists():
        files.append('preview.jpg')
    files += scene_files(model)
    # meta.json last: the web UI lists a model only once it is complete
    Robot(args.robot).upload(meta['name'], model, files + ['meta.json'])
    (model.parent / 'uploaded.json').write_text(json.dumps(
        {'time': time.time(), 'robot': args.robot, 'name': meta['name']}))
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
    bp.add_argument('--recording', help='recording id from ./envrec.sh list')
    bp.add_argument('--bag', help='a local bag folder instead of downloading, relative to work/')
    bp.add_argument('--name', help='model name in the web UI (default: Scan <number> <date>)')
    bp.add_argument('--voxel', type=float, default=0.02,
                    help='distance between dots in m (default 0.02; the live map has 0.05)')
    bp.add_argument('--max-depth', type=float, default=4.0,
                    help='ignore depth beyond this distance in m (default 4)')
    bp.add_argument('--no-upload', action='store_true')
    bp.add_argument('--no-scene', action='store_true', help='only the dots, no floor, walls, objects')
    an = sub.add_parser('analyse', help='find floor, walls and objects in a built model, upload')
    an.add_argument('--robot', help='address of the robot; without it nothing is uploaded')
    an.add_argument('--recording', required=True)
    an.add_argument('--bag', help='bag folder, if it is not work/<recording>/bag')
    an.add_argument('--name', help='new model name in the web UI')
    for sp in (bp, an):
        sp.add_argument('--objects', help='what to look for instead of the usual furniture, '
                                          'e.g. "chair,fire extinguisher,robot"')
        sp.add_argument('--no-objects', action='store_true', help='only floor and walls')
        sp.add_argument('--no-names', action='store_true',
                        help="keep the detector's words, without the vision language model")
    up = sub.add_parser('upload', help='upload a built model again')
    up.add_argument('--robot', required=True)
    up.add_argument('--recording', required=True)
    up.add_argument('--name')
    dl = sub.add_parser('download', help='only download a recording')
    dl.add_argument('--robot', required=True)
    dl.add_argument('--recording', required=True)
    pa = sub.add_parser('path', help='only the corrected camera path of a downloaded recording')
    pa.add_argument('--recording', required=True)
    gu = sub.add_parser('gui', help='run and check every step in the browser, edit the objects')
    gu.add_argument('--robot', help='address of the robot; can be entered in the GUI too')
    gu.add_argument('--port', type=int, default=8090)
    gu.add_argument('--host', default='127.0.0.1',
                    help='default: only this PC. 0.0.0.0: everyone in the network, there is no password')
    for sp in (lp, bp, an, up, dl, pa, gu):
        sp.add_argument('--work', default=os.environ.get('ENVREC_WORK', 'work'),
                        help='work folder (default: work/ next to envrec.sh)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', stream=sys.stdout)
    logging.getLogger('httpx').setLevel(logging.WARNING)     # a line per request to Hugging Face
    {'list': cmd_list, 'build': cmd_build, 'analyse': cmd_analyse, 'upload': cmd_upload,
     'download': cmd_download, 'path': cmd_path, 'gui': cmd_gui}[args.cmd](args)


if __name__ == '__main__':
    main()

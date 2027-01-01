"""envrec: NVBLOX dots from a recording of Environment Recording.

  envrec list   --robot 192.168.1.50:8080
  envrec build  --robot 192.168.1.50:8080 --recording 0003_20261222-201500 [--name "Kitchen"]
  envrec build  --bag 0003/bag --name Kitchen --no-upload   (a bag copied to work/0003/bag)
  envrec analyse --robot 192.168.1.50:8080 --recording 0003_20261222-201500   (floor, walls,
                                                objects of a model that was built before)
  envrec upload --robot 192.168.1.50:8080 --recording 0003_20261222-201500
  envrec merge  --recordings 0002_20261223-211029,0004_20261223-211958   (find how they fit together,
                                                then build the merged_... like a recording)
  envrec preview --recording 0003_20261222-201500   (a rough point cloud in seconds)
  envrec gui    [--robot 192.168.1.50:8080]   (all of this in the browser, and editing the objects)

Work folder per recording:
  work/<recording>/bag/            the downloaded recording (not downloaded twice)
  work/<recording>/model_nvblox/   cloud.ply (the point cloud, also for the web UI),
                                   trajectory.json (smooth path), preview.jpg, meta.json,
                                   scene.json, points.bin and photo_*.jpg
                                   (floor, walls, objects and photos of them),
                                   path.json (the path before and after the correction, for the GUI)
  work/<recording>/preview.ply     the rough point cloud of envrec preview
  work/<recording>/steps/          what the analysis found in each photo, for the GUI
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
MODEL = 'model_nvblox'


def model_name(rec_id: str, folder: Path = None) -> str:
    m = re.match(r'^(\d{4})_(\d{4})(\d{2})(\d{2})', rec_id)
    if m:
        return f'Scan {m.group(1)} {m.group(2)}-{m.group(3)}-{m.group(4)}'
    try:
        data = json.loads((folder / 'merge.json').read_text())
        parts = [r['id'] for r in data.get('recordings') or []] or data['sources']
        return ('Merged ' + ' '.join(p.split('_')[0] for p in parts))[:60]
    except (TypeError, OSError, ValueError, KeyError):
        return rec_id[:60]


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
    from .bagdata import open_recording
    from .path import camera_path, parts_of, save_path
    root = Path(args.work) / args.recording
    rec = open_recording(root / 'bag')
    save_path(root / MODEL / 'path.json', *camera_path(rec), parts_of(rec))


def cmd_merge(args):
    from .merge import run
    work = Path(args.work)
    ids = [r.strip() for r in args.recordings.split(',') if r.strip()]
    for rec in ids:
        if not (work / rec / 'bag').is_dir():
            raise SystemExit(f'{rec} is not on this PC: download it first')
    folder = work / (args.recording or f'merged_{datetime.datetime.now():%Y%m%d-%H%M%S}')
    folder.mkdir(parents=True, exist_ok=True)
    run(work, folder, ids)
    (folder / 'preview.ply').unlink(missing_ok=True)      # made with the earlier match
    if (folder / MODEL).exists():               # built with the earlier match: doesn't fit any more
        shutil.rmtree(folder / MODEL)
    LOG.info('Next: build --recording %s', folder.name)


def cmd_preview(args):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU visible in the container (NVIDIA Container Toolkit?)')
    from .preview import build
    root = Path(args.work) / args.recording
    LOG.info('== Quick preview')
    build(root / 'bag', root / 'preview.ply', args.max_depth)


def cmd_gui(args):
    from .gui import serve
    serve(Path(args.work), args.robot, args.host, args.port)


def cmd_build(args):
    work = Path(args.work)
    if args.bag:
        bag = Path(args.bag)
        rec_id = args.recording or bag.resolve().parent.name
    elif args.recording and (args.robot or (work / args.recording / 'merge.json').exists()):
        rec_id = args.recording
        bag = work / rec_id / 'bag'
    else:
        raise SystemExit('build needs --robot and --recording, or --bag')
    root, t0 = work / rec_id, time.time()
    root.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(root / 'envrec.log'))
    if not args.bag and not (root / 'merge.json').exists():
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
    result = build(bag, model, voxel=args.voxel, max_depth=args.max_depth, distances=args.distances)
    p = result['points']
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    (model / 'meta.json').write_text(json.dumps({
        'name': args.name or model_name(rec_id, root),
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
        'distances': args.distances,
        'build_minutes': round(result['minutes'], 1),
        # camera positions and viewing directions in recording order, for "Fly camera path"
        'photos': True,         # photo_<number>.jpg for each of them
        'path': [[*np.round(T[:3, 3], 3).tolist(), *np.round(T[:3, 2], 3).tolist()]
                 for T in result['cameras']],
    }))
    scene.clear(model)  # of an earlier build, it doesn't fit the new dots
    scene.forget_previous(model)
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
                  not args.no_names, args.every, not args.no_arrange)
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


def cmd_arrange(args):
    from . import scene
    model = Path(args.work) / args.recording / MODEL
    if not (model / 'scene.json').exists():
        raise SystemExit(f'{model} has no objects yet: run analyse first')
    scene.arrange_model(model, not args.off)


def cmd_photos(args):
    from .bagdata import distances_of, open_recording
    from .path import built_path, posed_photos
    from .scene import add_photos
    root = Path(args.work) / args.recording
    model = root / MODEL
    if not (model / 'cloud.ply').exists():
        raise SystemExit(f'{model} has no model: run build first')
    rec = open_recording(root / 'bag', distances=distances_of(model))
    photos = posed_photos(rec, *built_path(rec, model))
    if len(photos) != len(json.loads((model / 'meta.json').read_text())['path']):
        raise SystemExit('The model was built from other photos: run build again')
    add_photos(model, rec, photos)
    LOG.info('%d photos for the replay of the camera path', len(photos))


def upload(args, rec_id: str, model: Path):
    from .export import path_photos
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
    files += path_photos(model, len(meta.get('path', ()))) if meta.get('photos') else []
    only_cloud = getattr(args, 'only_cloud', False)
    if not only_cloud:      # the robot removes the old objects when it gets a new cloud
        files += [f for f in scene_files(model) if f not in files]
    # meta.json last: the web UI lists a model only once it is complete
    Robot(args.robot).upload(meta['name'], model, files + ['meta.json'])
    (model.parent / 'uploaded.json').write_text(json.dumps(
        {'time': time.time(), 'robot': args.robot, 'name': meta['name'],
         'objects': not only_cloud}))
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
    bp.add_argument('--distances', choices=('camera', 'infrared'), default='camera',
                    help='camera: as the depth camera measured them (default). infrared: worked out here from '
                         'its two infrared pictures: sharper edges and no holes, but 2 to 3 min more per '
                         'minute of recording')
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
        sp.add_argument('--every', type=int, default=1, choices=range(1, 101), metavar='N',
                        help='search only every Nth photo for objects: a quick, less complete result')
        sp.add_argument('--no-objects', action='store_true', help='only floor and walls')
        sp.add_argument('--no-names', action='store_true',
                        help="keep the detector's words, without the vision language model")
        sp.add_argument('--no-arrange', action='store_true',
                        help='leave the boxes and walls as they were found: not fitted together')
    up = sub.add_parser('upload', help='upload a built model again')
    up.add_argument('--robot', required=True)
    up.add_argument('--recording', required=True)
    up.add_argument('--name')
    up.add_argument('--only-cloud', action='store_true', help='without the objects and their boxes')
    ar = sub.add_parser('arrange', help='fit the boxes of a finished analysis together again: no doubles, '
                                        'flat on the walls. Takes seconds, analyse does it too')
    ar.add_argument('--recording', required=True)
    ar.add_argument('--off', action='store_true', help='back to the boxes and walls as they were found')
    ph = sub.add_parser('photos', help='add the photos for the replay of the camera path to a model of an '
                                       'older version; build and analyse do it too')
    ph.add_argument('--recording', required=True)
    dl = sub.add_parser('download', help='only download a recording')
    dl.add_argument('--robot', required=True)
    dl.add_argument('--recording', required=True)
    me = sub.add_parser('merge', help='match several recordings of the same place, to build one model')
    me.add_argument('--recordings', required=True, help='ids of downloaded recordings, with commas')
    me.add_argument('--recording', help='id of the result (default: merged_<date>-<time>)')
    pa = sub.add_parser('path', help='only the corrected camera path of a downloaded recording')
    pa.add_argument('--recording', required=True)
    pr = sub.add_parser('preview', help='a rough point cloud in seconds, as work/<recording>/preview.ply')
    pr.add_argument('--recording', required=True)
    pr.add_argument('--max-depth', type=float, default=4.0, help='m, farther measurements are not used')
    gu = sub.add_parser('gui', help='run and check every step in the browser, edit the objects')
    gu.add_argument('--robot', help='address of the robot; can be entered in the GUI too')
    gu.add_argument('--port', type=int, default=8090)
    gu.add_argument('--host', default='127.0.0.1',
                    help='default: only this PC. 0.0.0.0: everyone in the network, there is no password')
    for sp in (lp, bp, an, ar, ph, up, dl, me, pa, pr, gu):
        sp.add_argument('--work', default=os.environ.get('ENVREC_WORK', 'work'),
                        help='work folder (default: work/ next to envrec.sh)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', stream=sys.stdout)
    logging.getLogger('httpx').setLevel(logging.WARNING)     # a line per request to Hugging Face
    {'list': cmd_list, 'build': cmd_build, 'analyse': cmd_analyse, 'arrange': cmd_arrange, 'photos': cmd_photos,
     'upload': cmd_upload,
     'download': cmd_download, 'path': cmd_path, 'preview': cmd_preview, 'merge': cmd_merge,
     'gui': cmd_gui}[args.cmd](args)


if __name__ == '__main__':
    main()

"""The pipeline in the browser: http://localhost:8090, started with ./envrec.sh gui

A small web server (standard library only) for the page in web/. It lists the recordings here and on
the robot, runs the steps of the pipeline one after the other, each as a process of its own (so the
GPU memory is free again afterwards), and stores the changes made to the objects (scene.edit).

There is no login. It listens on this PC only, unless --host says otherwise, and other web pages
open in the same browser can't use it: see Handler.allowed().
"""

import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlsplit

import yaml

from . import scene
from .__main__ import MODEL, model_name
from .bagdata import INFRARED, INFRARED_INFO
from .robot import Robot

LOG = logging.getLogger('envrec.gui')
WEB = Path(__file__).with_name('web')
STEPS = ('download', 'match', 'preview', 'path', 'cloud', 'objects', 'upload')
RECORDING = re.compile(r'[0-9A-Za-z][0-9A-Za-z_.-]{0,80}')
ADDRESS = re.compile(r'[0-9A-Za-z][0-9A-Za-z.-]*(:[0-9]{1,5})?')
NAME = re.compile(r'[0-9A-Za-z][0-9A-Za-z _.()-]{0,59}')      # what the robot accepts
MODEL_FILE = re.compile(r'(cloud\.ply|meta\.json|path\.json|scene\.json|points\.bin|preview\.jpg'
                        r'|photo_[0-9]{4}\.jpg|found/(scene\.json|points\.bin))')
STEP_FILE = re.compile(r'steps/(steps\.jsonl|photo_[0-9]{4}\.jpg)|(match|preview)\.ply|match_[0-9]{1,4}\.jpg')
TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css',
         '.json': 'application/json', '.jpg': 'image/jpeg', '.woff2': 'font/woff2'}


class Refused(Exception):
    """An answer to the browser other than 200."""

    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status


def matching(pattern, value, what: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise Refused(400, f'Invalid {what}: {value!r}')
    return value


def number(value, low: float, high: float, what: str) -> float:
    if not isinstance(value, (int, float)) or not low <= value <= high:
        raise Refused(400, f'{what} must be between {low} and {high}')
    return value


class Jobs:
    """Runs steps one after the other, one recording at a time."""

    def __init__(self, work: Path):
        self.work = work
        self.lock = threading.Lock()
        self.lines: List[str] = []
        self.count = 0              # of the runs, so the page notices a new one
        self.recording: Optional[str] = None
        self.step: Optional[str] = None     # running now
        self.todo: List[str] = []
        self.failed: Optional[str] = None
        self.process: Optional[subprocess.Popen] = None
        self.canceled = False

    def busy(self, recording: str = None) -> bool:
        return self.step is not None and recording in (None, self.recording)

    def state(self, since: int = 0) -> Dict:
        with self.lock:
            return {'run': self.count, 'recording': self.recording, 'step': self.step,
                    'todo': self.todo[:], 'failed': self.failed, 'canceled': self.canceled,
                    'lines': self.lines[since:], 'next': len(self.lines)}

    def start(self, recording: str, commands: Dict[str, List[str]]):
        with self.lock:
            if self.step is not None:
                raise Refused(409, 'Another step is still running')
            self.count += 1
            self.lines, self.failed, self.canceled = [], None, False
            self.recording, self.todo = recording, list(commands)
            self.step = self.todo.pop(0)
        threading.Thread(target=self.run, args=(commands,), daemon=True).start()

    def run(self, commands: Dict[str, List[str]]):
        while True:
            code = 1
            try:
                with self.lock:
                    if not self.canceled:
                        self.process = subprocess.Popen(
                            [sys.executable, '-m', 'envrec', *commands[self.step], '--work', str(self.work)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors='replace', start_new_session=True)
                if not self.canceled:
                    for line in self.process.stdout:
                        # progress bars rewrite their line: only its last state counts
                        line = line.rstrip('\n').split('\r')[-1]
                        with self.lock:
                            self.lines.append(line)
                    code = self.process.wait()
            except OSError as err:
                self.lines.append(str(err))
            with self.lock:
                self.process = None
                if code or self.canceled:
                    self.failed, self.todo = self.step, []
                if not self.todo:
                    self.step = None
                    return
                self.step = self.todo.pop(0)

    def cancel(self):
        with self.lock:
            if self.step is None:
                return
            self.canceled = True
            process = self.process
        if process:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)     # a session of its own, so the pid is its group
                    process.wait(8)
                    return
                except ProcessLookupError:
                    return
                except subprocess.TimeoutExpired:
                    continue


class Gui:
    def __init__(self, work: Path, robot: Optional[str]):
        self.work = work.resolve()
        self.jobs = Jobs(self.work)
        self.settings = self.work / 'gui.json'
        self.editing = threading.Lock()
        if robot:
            self.set_robot(robot)

    @property
    def robot(self) -> str:
        try:
            return json.loads(self.settings.read_text())['robot']
        except (OSError, ValueError, KeyError):
            return ''

    def set_robot(self, address: str):
        address = address.strip().replace('http://', '').rstrip('/')
        if address:
            matching(ADDRESS, address, 'address')
        self.settings.write_text(json.dumps({'robot': address}))

    # ------------------------------------------------------------ what there is

    def local(self, folder: Path) -> Dict:
        """How far a recording has come on this PC."""
        model = folder / MODEL
        info, meta = {}, {}
        for file, target in ((folder / 'recording.json', info), (model / 'meta.json', meta)):
            try:
                target.update(json.loads(file.read_text()))
            except (OSError, ValueError):
                pass
        done = {'download': (folder / 'bag' / 'metadata.yaml').exists(),
                'preview': (folder / 'preview.ply').exists(),
                'path': (model / 'path.json').exists(),
                'cloud': (model / 'cloud.ply').exists() and bool(meta),
                'objects': (model / 'scene.json').exists() and (model / 'points.bin').exists()}
        uploaded = None
        try:
            uploaded = json.loads((folder / 'uploaded.json').read_text())
            files = [model / f for f in ('cloud.ply', 'scene.json')
                     if (model / f).exists() and (f == 'cloud.ply' or uploaded.get('objects', True))]
            uploaded['changed'] = any(f.stat().st_mtime > uploaded['time'] for f in files)
        except (OSError, ValueError):
            pass
        merged = self.merged(folder)
        if merged:
            done['download'] = done['match'] = (folder / 'match.ply').exists() and bool(merged['matches'])
        done['upload'] = bool(uploaded) and not uploaded['changed']
        edits = scene.read_edits(model)
        bag = folder / 'bag'
        original = model / 'found' / 'scene.json'
        if not original.exists():
            original = model / 'scene.json'
        return {'id': folder.name, 'started': info.get('started'), 'done': done, 'uploaded': uploaded,
                'edits': edits if done['objects'] else None,
                'previous': scene.previous_info(model),
                'size': sum(f.stat().st_size for f in bag.iterdir()) if bag.is_dir() else 0,
                'merged': merged, 'infrared': self.has_infrared(bag),
                'name': meta.get('name') or model_name(folder.name, folder),
                'meta': {k: meta.get(k) for k in ('points', 'voxel', 'max_depth', 'images',
                                                  'depth_images', 'poses', 'build_minutes', 'distances')},
                'edited': original.parent != model,     # found/ has what the analysis found
                # changes when there is something new to load
                'version': {k: f.stat().st_mtime if f.exists() else 0 for k, f in (
                    ('match', folder / 'match.ply'), ('preview', folder / 'preview.ply'),
                    ('path', model / 'path.json'), ('cloud', model / 'cloud.ply'), ('objects', original))}}

    @staticmethod
    def has_infrared(bag: Path) -> bool:
        """Does the recording have the infrared pictures for better edges, see stereo.py?"""
        try:
            info = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
            full = {t['topic_metadata']['name'] for t in info['topics_with_message_count'] if t['message_count']}
            return any(full.issuperset(pair + INFRARED_INFO) for pair in INFRARED)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            return False

    @staticmethod
    def merged(folder: Path) -> Optional[Dict]:
        """What merge.json says, without the thousands of poses."""
        try:
            data = json.loads((folder / 'merge.json').read_text())
            return {'sources': data['sources'], 'left_out': data.get('left_out') or [],
                    'matches': data.get('matches') or [],
                    'recordings': [{'id': r['id'], 'color': r['color']} for r in data.get('recordings') or []]}
        except (OSError, ValueError, KeyError):
            return None

    def merge(self, order: Dict) -> str:
        """A new entry for these recordings, and the search for how they fit together."""
        ids = order.get('recordings')
        if not isinstance(ids, list) or not 2 <= len(set(map(str, ids))) <= 8:
            raise Refused(400, 'Choose 2 to 8 recordings')
        for rec in ids:
            folder = self.work / matching(RECORDING, rec, 'recording')
            if not (folder / 'bag' / 'metadata.yaml').exists():
                raise Refused(400, f'{rec} is not on this PC: download it first')
        if self.jobs.busy():
            raise Refused(409, 'Another step is still running')
        folder = self.work / f'merged_{datetime.datetime.now():%Y%m%d-%H%M%S}'
        folder.mkdir()
        (folder / 'merge.json').write_text(json.dumps({'sources': sorted(set(ids))}))
        self.run({'recording': folder.name, 'steps': ['match']})
        return folder.name

    def unmerge(self, rec: str):
        """Removes a merged model. Only those: they can be made again from their recordings."""
        folder = self.work / matching(RECORDING, rec, 'recording')
        if folder.is_symlink() or not (folder / 'merge.json').is_file() or (folder / 'bag').exists():
            raise Refused(400, 'Only merged scans can be removed here')
        if self.jobs.busy(rec):
            raise Refused(409, 'Wait until the running step has finished')
        shutil.rmtree(folder)

    def state(self, ask_robot: bool = True) -> Dict:
        found = {}
        for folder in self.work.iterdir():
            if RECORDING.fullmatch(folder.name) and (
                    (folder / 'bag').is_dir() or (folder / 'merge.json').exists()):
                found[folder.name] = self.local(folder)
        address, error = self.robot, None
        if address and ask_robot:
            try:
                for r in Robot(address).state(timeout=4)['recordings']:
                    mine = found.setdefault(r['id'], self.local(self.work / r['id']))
                    mine.update(on_robot=True, state=r['state'], duration=r.get('duration'),
                                started=r.get('started') or mine['started'])
                    if not mine['done']['download']:
                        mine['size'] = r['size']
            except (OSError, ValueError, KeyError) as err:
                error = str(err)
        return {'robot': address, 'robot_error': error,
                'recordings': sorted(found.values(), key=lambda r: r['id'], reverse=True)}

    # ------------------------------------------------------------ what to do

    def run(self, order: Dict):
        rec = matching(RECORDING, order.get('recording'), 'recording')
        steps = order.get('steps')
        if not isinstance(steps, list) or not steps or any(s not in STEPS for s in steps):
            raise Refused(400, 'No such step')
        options = order.get('options') or {}
        name = str(options.get('name') or '').strip()
        named = [f'--name={matching(NAME, name, "name (letters, digits, spaces and - _ . ( ) only)")}'] if name else []
        this = f'--recording={rec}'
        commands: Dict[str, List[str]] = {}
        for step in STEPS:                      # always in this order
            if step not in steps:
                continue
            if step in ('download', 'upload'):
                if not self.robot:
                    raise Refused(400, 'Enter the address of the robot first')
                commands[step] = [step, f'--robot={self.robot}', this, *(named if step == 'upload' else [])]
                if step == 'upload' and options.get('with_objects') is False:
                    commands[step].append('--only-cloud')
            elif step == 'match':
                merged = self.merged(self.work / rec)
                if not merged:
                    raise Refused(400, 'This is a single recording')
                commands[step] = ['merge', this, f'--recordings={",".join(merged["sources"])}']
            elif step == 'path':
                commands[step] = ['path', this]
            elif step == 'preview':
                commands[step] = ['preview', this,
                                  f'--max-depth={number(options.get("max_depth", 4), 1, 10, "Depth")}']
            elif step == 'cloud':
                commands[step] = ['build', this, f'--bag={self.work / rec / "bag"}', '--no-scene',
                                  '--no-upload', *named,
                                  f'--voxel={number(options.get("voxel", 0.02), 0.01, 0.1, "Dot spacing")}',
                                  f'--max-depth={number(options.get("max_depth", 4), 1, 10, "Depth")}',
                                  *(['--distances=infrared'] if options.get('infrared') is True
                                    and self.has_infrared(self.work / rec / 'bag') else [])]
            else:
                words = ','.join(w.strip() for w in str(options.get('objects') or '').split(',') if w.strip())
                commands[step] = ['analyse', this, *([f'--objects={words}'] if words else []),
                                  *(['--no-names'] if options.get('names') is False else []),
                                  *(['--no-arrange'] if options.get('arrange') is False else []),
                                  f'--every={int(number(options.get("every", 1), 1, 100, "Photos"))}']
        self.jobs.start(rec, commands)

    def arrange(self, rec: str, on):
        """Fit the boxes to each other and to the walls, or show them as they were found."""
        model = self.work / matching(RECORDING, rec, 'recording') / MODEL
        if not isinstance(on, bool):
            raise Refused(400, 'on must be true or false')
        if self.jobs.busy(rec):
            raise Refused(409, 'Wait until the running step has finished')
        if not (model / 'scene.json').exists():
            raise Refused(404, 'This scan has no objects yet')
        with self.editing:
            scene.arrange_model(model, on)

    def restore(self, rec: str):
        """Bring back the objects from before the last search; again to undo that."""
        model = self.work / matching(RECORDING, rec, 'recording') / MODEL
        with self.editing:
            if self.jobs.busy(rec):
                raise Refused(409, 'Wait until the running step has finished')
            try:
                scene.restore(model)
            except ValueError as err:
                raise Refused(404, str(err))

    def edit(self, rec: str, edits: Dict):
        model = self.work / matching(RECORDING, rec, 'recording') / MODEL
        if self.jobs.busy(rec):
            raise Refused(409, 'Wait until the running step has finished')
        if not (model / 'scene.json').exists():
            raise Refused(404, 'This scan has no objects yet')
        names, deleted = edits.get('names'), edits.get('deleted')
        if not isinstance(names, dict) or not isinstance(deleted, list) \
                or not all(isinstance(k, int) for k in deleted):
            raise Refused(400, 'Invalid changes')
        clean = {}
        for key, name in names.items():
            name = ' '.join(str(name).split())
            if not key.isdigit() or not 1 <= len(name) <= 40:
                raise Refused(400, 'Names have 1 to 40 characters')
            clean[key] = name
        try:
            with self.editing:
                scene.edit(model, clean, sorted(set(deleted)))
        except ValueError as err:
            raise Refused(409, str(err))

    def models(self) -> List[Dict]:
        """The finished models as the robot lists them, for its 3D view (view.html)."""
        out = []
        for meta_file in self.work.glob(f'*/{MODEL}/meta.json'):
            model, cloud = meta_file.parent, meta_file.with_name('cloud.ply')
            if not RECORDING.fullmatch(model.parent.name) or not cloud.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text())
            except (OSError, ValueError):
                continue
            out.append({**{k: v for k, v in meta.items() if k != 'path'}, 'name': model.parent.name,
                        'file': 'cloud.ply', 'size': cloud.stat().st_size, 'modified': cloud.stat().st_mtime,
                        'preview': (model / 'preview.jpg').exists(),
                        'scene': (model / 'scene.json').exists() and (model / 'points.bin').exists()})
        return sorted(out, key=lambda m: m['name'], reverse=True)

    def file(self, rec: str, name: str) -> Path:
        matching(RECORDING, rec, 'recording')
        if MODEL_FILE.fullmatch(name):
            return self.work / rec / MODEL / name
        if STEP_FILE.fullmatch(name):
            return self.work / rec / name
        raise Refused(404, 'No such file')


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    gui: Gui
    local_only = True

    def log_message(self, *args):
        pass

    def allowed(self, write: bool):
        """Other web sites must not steer this server through the user's browser: they can't add this
        header without being asked first, and a foreign name for this address shows in Host."""
        host = (self.headers.get('Host') or '').rsplit(':', 1)[0]
        if self.local_only and host not in ('localhost', '127.0.0.1'):
            raise Refused(403, 'Open this page as http://localhost')
        if write and self.headers.get('X-Envrec') != '1':
            raise Refused(403, 'Only for the page of this server')

    def answer(self, body: bytes, kind: str = 'application/json', status: int = 200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        try:
            fh = open(path, 'rb')
        except OSError:
            raise Refused(404, 'No such file')
        with fh:
            size = os.fstat(fh.fileno()).st_size
            self.send_response(200)
            self.send_header('Content-Type', TYPES.get(path.suffix, 'application/octet-stream'))
            self.send_header('Content-Length', str(size))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            shutil.copyfileobj(fh, self.wfile) if size else None

    def handle_request(self, write: bool):
        try:
            body = {}
            if write:
                size = int(self.headers.get('Content-Length') or 0)
                if size > 1 << 20:
                    self.close_connection = True
                    raise Refused(413, 'Too much')
                raw = self.rfile.read(size)     # read before refusing: the connection stays usable
                self.allowed(True)
                body = json.loads(raw or b'{}')
                if not isinstance(body, dict):
                    raise Refused(400, 'Invalid request')
            else:
                self.allowed(False)
            self.route(write, urlsplit(self.path), body)
        except Refused as err:
            self.answer(json.dumps({'detail': str(err)}).encode(), status=err.status)
        except ValueError as err:
            self.answer(json.dumps({'detail': str(err)}).encode(), status=400)
        except ConnectionError:                 # the browser went away
            self.close_connection = True

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def route(self, write: bool, url, body: Dict):
        parts = [unquote(p) for p in url.path.strip('/').split('/')]
        if write:
            if parts == ['api', 'run']:
                self.gui.run(body)
            elif parts == ['api', 'merge']:
                return self.answer(json.dumps({'recording': self.gui.merge(body)}).encode())
            elif len(parts) == 3 and parts[:2] == ['api', 'unmerge']:
                self.gui.unmerge(parts[2])
            elif parts == ['api', 'cancel']:
                self.gui.jobs.cancel()
            elif parts == ['api', 'robot']:
                self.gui.set_robot(str(body.get('robot') or ''))
            elif len(parts) == 3 and parts[:2] == ['api', 'edits']:
                self.gui.edit(parts[2], body)
            elif len(parts) == 3 and parts[:2] == ['api', 'arrange']:
                self.gui.arrange(parts[2], body.get('on'))
            elif len(parts) == 3 and parts[:2] == ['api', 'restore']:
                self.gui.restore(parts[2])
            else:
                raise Refused(404, 'Not found')
            return self.answer(b'{"ok": true}')
        if parts == ['api', 'state']:
            return self.answer(json.dumps(self.gui.state('local' not in url.query)).encode())
        if parts == ['api', 'job']:
            since = int(parse_qs(url.query).get('since', ['0'])[0])
            return self.answer(json.dumps(self.gui.jobs.state(max(0, since))).encode())
        if parts == ['api', 'reconstruction']:
            return self.answer(json.dumps({'models': self.gui.models()}).encode())
        if len(parts) == 5 and parts[:3] == ['api', 'reconstruction', 'models']:
            return self.send_file(self.gui.file(parts[3], parts[4]))
        if len(parts) >= 3 and parts[0] == 'files':
            path = self.gui.file(parts[1], '/'.join(parts[2:]))
            if path.suffix == '.jsonl' and not path.exists():
                return self.answer(b'')         # the page asks for it before the analysis has begun
            return self.send_file(path)
        path = (WEB / ('/'.join(parts) or 'index.html')).resolve()
        if WEB.resolve() not in path.parents:
            raise Refused(404, 'Not found')
        return self.send_file(path)


def serve(work: Path, robot: Optional[str], host: str, port: int):
    Handler.gui = Gui(work, robot)
    Handler.local_only = host in ('127.0.0.1', 'localhost')
    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as err:
        raise SystemExit(f'Port {port} is not free ({err}). Try: ./envrec.sh gui --port {port + 1}')
    server.daemon_threads = True

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)         # process 1 of a container ignores it otherwise
    LOG.info('Open http://localhost:%d in the browser. Ctrl+C stops it', port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        Handler.gui.jobs.cancel()

"""HTTP client for the feature manager on the robot (port 8080): list and download recordings,
upload the finished model. Only the standard library, files are streamed."""

import http.client
import json
import logging
from pathlib import Path
import time
from typing import Dict, List
from urllib.parse import quote, urlsplit
import urllib.request

LOG = logging.getLogger('envrec.robot')
CHUNK = 1 << 20


class Robot:
    def __init__(self, address: str):
        if '://' not in address:
            address = 'http://' + address
        parts = urlsplit(address)
        self.host = parts.hostname
        self.port = parts.port or 8080
        self.base = f'http://{self.host}:{self.port}'

    def state(self, timeout: float = 20) -> Dict:
        with urllib.request.urlopen(f'{self.base}/api/reconstruction', timeout=timeout) as res:
            return json.load(res)

    def recording(self, rec_id: str) -> Dict:
        for rec in self.state()['recordings']:
            if rec['id'] == rec_id:
                return rec
        raise SystemExit(f'The robot has no recording {rec_id!r} (see: ./envrec.sh list)')

    def download(self, rec_id: str, target: Path):
        rec = self.recording(rec_id)
        if rec['state'] == 'recording':
            raise SystemExit(f'{rec_id} is still recording: stop Environment Recording first')
        if rec['state'] == 'incomplete':
            LOG.warning('%s was not closed properly (power cut?): its bag may be unreadable', rec_id)
        files: List[Dict] = rec['files']
        total = sum(f['size'] for f in files)
        LOG.info('Downloading %s: %d files, %.2f GB', rec_id, len(files), total / 1e9)
        for f in files:
            path = target / f['path']
            if path.exists() and path.stat().st_size == f['size']:
                continue  # from an earlier run
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f'{self.base}/api/reconstruction/recordings/{quote(rec_id)}/files/{quote(f["path"])}'
            tmp = path.with_name(path.name + '.part')
            start, got, last = time.time(), 0, 0.0
            with urllib.request.urlopen(url, timeout=60) as res, open(tmp, 'wb') as out:
                while True:
                    chunk = res.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if time.time() - last > 5:
                        last = time.time()
                        LOG.info('  %s: %.0f / %.0f MB (%.1f MB/s)', f['path'], got / 1e6,
                                 f['size'] / 1e6, got / 1e6 / max(time.time() - start, 1e-3))
            if got != f['size']:
                raise RuntimeError(f'{f["path"]}: got {got} of {f["size"]} bytes')
            tmp.replace(path)

    def upload(self, name: str, folder: Path, files: List[str]):
        no_photos = False
        photos = [f for f in files if f.startswith('photo_')]
        if photos:
            LOG.info('With %d photos (%.1f MB)', len(photos),
                     sum((folder / f).stat().st_size for f in photos) / 1e6)
        for fname in files:
            photo = fname.startswith('photo_')
            if photo and no_photos:
                continue
            path = folder / fname
            size = path.stat().st_size
            if not photo:
                LOG.info('Uploading %s (%.1f MB)', fname, size / 1e6)
            conn = http.client.HTTPConnection(self.host, self.port, timeout=120)
            conn.putrequest('PUT', f'/api/reconstruction/models/{quote(name)}/{quote(fname)}')
            conn.putheader('Content-Type', 'application/octet-stream')
            conn.putheader('Content-Length', str(size))
            conn.endheaders()
            with open(path, 'rb') as fh:
                try:
                    while True:
                        chunk = fh.read(CHUNK)
                        if not chunk:
                            break
                        conn.send(chunk)
                except ConnectionError:     # refused before all was sent: the answer says why
                    pass
            res = conn.getresponse()
            body = res.read().decode(errors='replace')
            conn.close()
            if photo and res.status == 400:
                no_photos = True    # the rest of the model is fine without them
                LOG.warning('The feature manager on the robot is too old for photos: '
                            'update it, then upload again')
            elif res.status >= 300:
                raise RuntimeError(f'Upload of {fname} failed: {res.status} {body}')

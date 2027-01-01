"""What the photos say about the way of the camera.

Depth images reach 4 m and show little where nothing is near: outdoors, in halls, along smooth walls. Photos show
far more, and far away things tell exactly how the camera turned. So the same details (SIFT) are found in photos
taken one after the other and in those of the same place at another time. A detail of one photo lies on a ray, at
a distance that is the same for all the others that show it: where it should be in them and where it is differ by
some pixels, and refine.py moves the cameras until they don't. Distances that the depth camera measured
are used, too; they give the scale.
"""

from concurrent.futures import ThreadPoolExecutor
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .bagdata import COLOR_TOPIC, open_bag, stamp_of
from .geometry import invert

LOG = logging.getLogger('envrec.visual')
DETAILS = 2000              # per photo
NEXT = (1, 2, 4, 8, 16)     # photos right after are compared, and
AGAIN = 12                  # up to so many of the same place at another time, out of
TRIED = 30                  # those nearest to it
NEAR, SAME_WAY = 5.0, 0.5   # m, and cosine between the directions they look in
LATE = 0.05                 # s between a depth image and its photo at most
LEAST, SHARE = 20, 0.3      # details that must agree on how the camera moved, and share of all that look alike
KEPT = 250                  # details per photo that are used, those that most others show
MOST = 14                   # others per photo
GATES = (40, 25, 16, 10, 6, 4, 3, 3, 3, 3, 3, 3)    # pixels, further off is a mistake. One per round of refine.solve()
SAY = 0.15                  # the details of a photo are wrong together, so each counts only so much
FAR = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.8, 3.0)     # 1/m, distances that are tried first
WORKERS = min(8, os.cpu_count() or 4)


def photos_of(rec, stamps: np.ndarray) -> List[Tuple[int, float]]:
    """(number of the depth image, time of its photo), for those that have one."""
    have = np.sort(np.array(rec.color_stamps))
    at = np.clip(np.searchsorted(have, stamps), 1, len(have) - 1)
    at -= (stamps - have[at - 1]) < (have[at] - stamps)
    return [(k, float(have[i])) for k, i in enumerate(at) if abs(have[i] - stamps[k]) < LATE]


def details(rec, wanted: List[Tuple[int, float]], at: List, look: List):
    """Fills in the pixels (as x/z, y/z) and the looks of the details, per depth image."""
    number: Dict[float, List[int]] = {}
    for k, t in wanted:
        number.setdefault(t, []).append(k)

    def find(item):
        t, jpeg = item
        grey = cv2.cvtColor(rec.decode_photo(jpeg), cv2.COLOR_RGB2GRAY)
        grey = cv2.createCLAHE(3.0, (8, 8)).apply(grey)
        keys, d = cv2.SIFT_create(DETAILS, contrastThreshold=0.02).detectAndCompute(grey, None)
        if d is None:
            return t, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        x = (np.array([k.pt for k in keys]) - rec.K[:2, 2]) / rec.K[[0, 1], [0, 1]]
        return t, x.astype(np.float32), np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6)).astype(np.float32)

    def take(batch):
        for t, x, d in pool.map(find, batch):
            for k in number[t]:
                at[k], look[k] = x, torch.tensor(d, device='cuda').half()
    with ThreadPoolExecutor(WORKERS) as pool, open_bag(rec.bag) as reader:
        conns, batch = [c for c in reader.connections if c.topic == COLOR_TOPIC], []
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            if stamp_of(msg) in number:
                batch.append((stamp_of(msg), bytes(msg.data)))
                if len(batch) == 64:
                    take(batch)
                    batch = []
        take(batch)


def alike(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Numbers of the details that look alike in both, and like nothing else there."""
    if len(a) < LEAST or len(b) < LEAST:
        return np.zeros((0, 2), int)
    like = (a @ b.T).float()
    best, where = like.topk(2, 1)
    k = torch.arange(len(a), device='cuda')
    away = (2 - 2 * best).clamp(min=0).sqrt()
    ok = (like.argmax(0)[where[:, 0]] == k) & (away[:, 0] < 0.85 * away[:, 1])
    return torch.stack([k[ok], where[ok, 0]], 1).cpu().numpy()


def candidates(T: np.ndarray, part: np.ndarray, have: np.ndarray) -> Tuple[List, List]:
    """Pairs of photos that may show the same: one after the other, and at another time."""
    n = len(T)
    near = [(i, i + g) for g in NEXT for i in range(n - g) if part[i] == part[i + g] and have[i] and have[i + g]]
    far, eye, way = [], T[:, :3, 3], T[:, :3, 2]
    for i in range(n):
        j = np.arange(i + 1, n)
        j = j[have[j] & ((j > i + max(NEXT)) | (part[j] != part[i])) & (way[j] @ way[i] > SAME_WAY)]
        dist = np.linalg.norm(eye[j] - eye[i], axis=1)
        j = j[dist < NEAR][np.argsort(dist[dist < NEAR], kind='stable')]
        if have[i] and len(j):          # spread over all of them: neighbours show the same
            far += [(i, int(x)) for x in np.unique(j[np.linspace(0, len(j) - 1, min(len(j), TRIED)).astype(int)])]
    return near, far


class Seen:
    """Details and the photos that show them. Every photo is the first of some: its details and up to MOST others
    with them. All in units of x/z."""

    def __init__(self, rec, stamps: np.ndarray, T: np.ndarray, odom: np.ndarray, part: np.ndarray, images=None):
        t0, n = time.time(), len(stamps)
        self.pixel = 1 / rec.K[0, 0]
        # from the depth camera to the camera of the photo, a little later or earlier
        self.C = np.tile(np.eye(4), (n, 1, 1))
        at: List[Optional[np.ndarray]] = [None] * n
        look: List[Optional[torch.Tensor]] = [None] * n
        for one, source in enumerate(getattr(rec, 'parts', [rec])):        # several if they are merged
            mine, wanted = np.nonzero(part == one)[0], []
            for k, t in photos_of(source, stamps[mine]):
                M = source.tf.lookup('odom', source.color_frame, t)
                if M is not None:
                    self.C[mine[k]] = invert(odom[mine[k]]) @ M
                    wanted.append((int(mine[k]), t))
            details(source, wanted, at, look)
        have = np.array([x is not None for x in at])
        near, far = candidates(T @ self.C, part, have)
        links: List[List] = [[] for _ in range(n)]
        again = 0

        def check(pair):
            """The details that agree on one motion of the camera."""
            i, j, m = pair
            if len(m) < LEAST:
                return None
            E, ok = cv2.findEssentialMat(at[i][m[:, 0]].astype(float), at[j][m[:, 1]].astype(float), np.eye(3),
                                         cv2.USAC_MAGSAC, 0.999, self.pixel, 500)
            if E is None or ok.sum() < LEAST or ok.mean() < SHARE:
                return None
            return i, j, m[ok.ravel() > 0]
        with ThreadPoolExecutor(WORKERS) as pool:
            for some in (near, far):
                for s in range(0, len(some), 2000):
                    found = [(i, j, alike(look[i], look[j])) for i, j in some[s:s + 2000]]
                    for x in pool.map(check, found):
                        if x:
                            i, j, m = x
                            links[i].append((j, m, some is far))
                            links[j].append((i, m[:, ::-1], some is far))
                            again += some is far
        del look
        torch.cuda.empty_cache()
        self.pairs, self.again = sum(map(len, links)) // 2, again
        rng = np.random.default_rng(0)
        first, other, here, there = [], [], [], []
        for i, mine in enumerate(links):
            if not mine:
                continue
            late = [x for x in mine if x[2]]
            late = [late[k] for k in rng.permutation(len(late))[:AGAIN]]
            mine = ([x for x in mine if not x[2]] + late)
            mine = [mine[k] for k in rng.permutation(len(mine))[:MOST]] if len(mine) > MOST else mine
            count = np.zeros(len(at[i]), int)
            for _, m, _ in mine:
                count[m[:, 0]] += 1
            use = np.argsort(-count - rng.random(len(count)), kind='stable')[:KEPT]
            use = use[count[use] > 0]
            y = np.full((MOST, KEPT, 2), np.nan, np.float32)
            x = np.full((KEPT, 2), np.nan, np.float32)
            x[:len(use)] = at[i][use]
            number = np.full(len(at[i]), -1)
            number[use] = np.arange(len(use))
            who = np.full(MOST, i)
            for s, (j, m, _) in enumerate(mine):
                k = number[m[:, 0]]
                y[s, k[k >= 0]] = at[j][m[k >= 0, 1]]
                who[s] = j
            first.append(i), other.append(who), here.append(x), there.append(y)
        self.first, self.other = np.array(first, int), np.array(other, int).reshape(-1, MOST)
        self.x = torch.tensor(np.array(here).reshape(-1, KEPT, 2))
        self.y = torch.tensor(np.array(there).reshape(-1, MOST, KEPT, 2))
        self.near = torch.zeros(self.x.shape[:2])           # 1/distance that the depth camera measured, 0: none
        if images is not None:
            self.measure(images)
        LOG.info('Photos: %d pairs show the same, %d of them taken at another time; %.0f s', self.pairs, self.again,
                 time.time() - t0)

    def measure(self, images):
        """Distance of the details, from the depth image taken together with the photo."""
        for s, k in enumerate(self.first):
            M = torch.tensor(invert(self.C[k]), dtype=torch.float32, device='cuda')
            z = images.z[k]
            ok = z > 0
            # the surface around each detail, seen from the camera of the photo
            C = torch.linalg.inv(M)
            p = (images.ray[ok] * z[ok, None]) @ C[:3, :3].T + C[:3, 3]
            if len(p) < 50:
                continue
            uv = p[:, :2] / p[:, 2:]
            gap = torch.cdist(torch.nan_to_num(self.x[s].cuda(), nan=1e3), uv)
            d, i = gap.topk(4, 1, largest=False)
            z4 = p[:, 2][i]
            flat = (d[:, 3] < 0.02) & (z4.max(1).values - z4.min(1).values < 0.04 + 0.05 * z4[:, 0])
            self.near[s] = torch.where(flat, 1 / z4.median(1).values, torch.zeros_like(d[:, 0])).cpu()

    def holds(self, part: np.ndarray) -> np.ndarray:
        """Is the way to the image before known from photos?"""
        out = np.zeros(len(part), bool)
        for i, others in zip(self.first, self.other):
            out[i] |= np.any((others < i) & (others >= i - max(NEXT)) & (part[others] == part[i]))
            later = others[(others > i) & (others <= i + max(NEXT))]
            out[later] = True
        return out

    def __len__(self):
        return len(self.first)

    def terms(self, T: np.ndarray, gate: float, error: float = 0.0, use=None):
        """For the photos in parts: (poses [m, 1 + MOST], matrix [m, 6 (1 + MOST), same], vector, off in pixels).
        T: poses of the depth images. error: see bagdata.nearer()."""
        cam = T @ self.C
        # a motion of the depth camera, as one of the camera of the photo
        A = np.linalg.inv(self.C)
        R, t = A[:, :3, :3], A[:, :3, 3]
        S = np.zeros_like(R)
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -t[:, 2], t[:, 1], -t[:, 0]
        S -= S.transpose(0, 2, 1)
        Ad = np.zeros((len(T), 6, 6))
        Ad[:, :3, :3], Ad[:, 3:, 3:], Ad[:, :3, 3:] = R, R, S @ R
        every = np.arange(len(self)) if use is None else use
        for s in range(0, len(every), 64):
            i = every[s:s + 64]
            who = np.c_[self.first[i], self.other[i]]
            M = torch.tensor(np.linalg.inv(cam[who[:, 1:]]) @ cam[who[:, :1]], device='cuda')
            J = torch.tensor(Ad[who], device='cuda')
            yield (who, *self.part(M, J, self.x[i].cuda().double(), self.y[i].cuda().double(),
                                   self.near[i].cuda().double(), gate, error))

    def part(self, M, Ad, x, y, near, gate, error):
        m, o, k = y.shape[:3]
        ok = ~torch.isnan(y[..., 0])
        y = torch.nan_to_num(y)
        ray = torch.nan_to_num(torch.cat([x, torch.ones_like(x[..., :1])], -1))         # [m, k, 3]
        turned = torch.einsum('moij,mkj->moki', M[..., :3, :3], ray)
        shift = M[..., :3, 3][:, :, None]                                               # [m, o, 1, 3]
        size = gate * self.pixel / 2.5
        # corrected like the depth images: 1/z + error
        known = near > 0
        near = torch.where(known, near + error, near)
        sigma = 0.03                            # 1/m: 3 cm at 1 m, 27 cm at 3 m

        def off(rho):
            q = turned + shift * rho[:, None, :, None]
            z = q[..., 2].clamp(min=0.05)
            return q, z, q[..., :2] / z[..., None] - y, ok & (q[..., 2] > 0.05)

        def cost(rho):
            _, _, r, seen = off(rho)
            bad = torch.log1p((r ** 2).sum(-1) / size ** 2)
            bad = torch.where(seen, bad, torch.where(ok, torch.full_like(bad, 5.0), torch.zeros_like(bad))).sum(1)
            return bad + known * torch.log1p(((rho - near) / sigma) ** 2)
        tries = torch.stack([torch.full_like(near, f) for f in FAR] + [torch.where(known, near, 0 * near)])
        rho = tries.gather(0, torch.stack([cost(t) for t in tries]).argmin(0)[None])[0]
        for step in range(7):
            q, z, r, seen = off(rho)
            w = seen / (1 + (r ** 2).sum(-1) / size ** 2) ** 2
            # how the place in the other photo changes with the distance
            d = (shift[..., :2] - q[..., :2] / z[..., None] * shift[..., 2:]) / z[..., None]
            wn = known / sigma ** 2 / (1 + ((rho - near) / (3 * sigma)) ** 2) ** 2
            px = self.pixel ** 2
            H = (w * (d ** 2).sum(-1)).sum(1) / px + wn + 1e-4
            if step < 6:
                g = (w * (d * r).sum(-1)).sum(1) / px + wn * (rho - near)
                rho = (rho - (g / H).clamp(-0.5, 0.5)).clamp(0, 5)
        # by motions of the first and of the other camera, in their own frames; for X in front of the other one
        # scaled by rho, so that it works for what is endlessly far away
        iz = 1 / z
        P = torch.zeros((m, o, k, 2, 3), dtype=x.dtype, device=x.device)
        P[..., 0, 0] = P[..., 1, 1] = iz
        P[..., 0, 2], P[..., 1, 2] = -q[..., 0] * iz ** 2, -q[..., 1] * iz ** 2

        def cross(a):
            C = torch.zeros((*a.shape[:-1], 3, 3), dtype=a.dtype, device=a.device)
            C[..., 0, 1], C[..., 0, 2], C[..., 1, 2] = -a[..., 2], a[..., 1], -a[..., 0]
            return C - C.transpose(-1, -2)
        PR = torch.einsum('mokab,mobc->mokac', P, M[..., :3, :3])
        rh = rho[:, None, :, None, None]
        Ja = torch.cat([PR * rh, -torch.einsum('mokab,mkbc->mokac', PR, cross(ray))], -1)
        Jb = torch.cat([-P * rh, torch.einsum('mokab,mokbc->mokac', P, cross(q))], -1)
        Ja = torch.einsum('mokab,mbc->mokac', Ja, Ad[:, 0])
        Jb = torch.einsum('mokab,mobc->mokac', Jb, Ad[:, 1:])
        W = w * SAY / px
        n = 6 * (1 + o)
        H6 = torch.zeros((m, n, n), dtype=x.dtype, device=x.device)
        v = torch.zeros((m, n), dtype=x.dtype, device=x.device)
        L = torch.zeros((m, k, n), dtype=x.dtype, device=x.device)
        WJa = Ja * W[..., None, None]
        H6[:, :6, :6] = torch.einsum('mokai,mokaj->mij', WJa, Ja)
        v[:, :6] = torch.einsum('mokai,moka->mi', WJa, r)
        L[:, :, :6] = torch.einsum('mokai,moka->mki', WJa, d)
        WJb = Jb * W[..., None, None]
        cr = torch.einsum('mokai,mokaj->moij', WJa, Jb)
        own = torch.einsum('mokai,mokaj->moij', WJb, Jb)
        vb = torch.einsum('mokai,moka->moi', WJb, r)
        Lb = torch.einsum('mokai,moka->moki', WJb, d)
        for s in range(o):
            a = slice(6 * s + 6, 6 * s + 12)
            H6[:, :6, a], H6[:, a, :6] = cr[:, s], cr[:, s].transpose(1, 2)
            H6[:, a, a], v[:, a], L[:, :, a] = own[:, s], vb[:, s], Lb[:, s]
        # the distances follow the cameras: they are taken out of the equations
        Hr = H * SAY
        gr = ((w * (d * r).sum(-1)).sum(1) / px + wn * (rho - near)) * SAY
        H6 -= torch.einsum('mki,mkj->mij', L / Hr[..., None], L)
        v -= torch.einsum('mki,mk->mi', L / Hr[..., None], gr)
        return H6.cpu().numpy(), v.cpu().numpy(), (r.norm(dim=-1) / self.pixel)[seen].cpu().numpy()

    def off(self, T: np.ndarray, error: float = 0.0, use=None) -> Tuple[float, float]:
        """How far the details are from where they should be, pixels: median, and share of more than 5."""
        r = [x[3] for x in self.terms(T, 5.0, error, use)]
        r = np.concatenate(r) if r else np.zeros(0)
        return (float(np.median(r)), float((r > 5).mean())) if len(r) else (0.0, 0.0)

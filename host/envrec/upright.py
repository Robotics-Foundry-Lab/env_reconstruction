"""Ties the path together where the same upright things are seen again from another side.

A gate post from the front and from behind: no photo and no surface is the same in both, and a wire fence has
no surface at all. But the post stands in one place. So short pieces of the way are drawn from above, only what
is between knee and head, and pieces that show the same place at another time are laid over each other. Along a
smooth fence every shift fits equally well; then the tie says nothing in this direction.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import torch

from .bagdata import nearer

LOG = logging.getLogger('envrec.upright')
LOW, HIGH = 0.35, 1.6       # m over the floor
FAR = 3.5                   # m from the camera, further away it is too inexact
CELL = 0.04                 # m
PIECE, CORNER = 2.5, 50.0   # m, deg of way that are drawn together
LATER = 15.0                # s
REACH = 0.6                 # m, shifts that are tried,
TURNS = (-3, -2, -1, 0, 1, 2, 3)        # deg, and turns
LEAST = 60                  # cells that both show
GOOD = 0.35                 # share of them that must fit at the best place
DOUBT = 0.02                # difference of that share that means nothing
SURE = 0.03                 # m, 0.6 deg: as exact as it gets
SAY = 3.0                   # photos are less sure than their thousands of details claim: their errors add up


class Upright:
    """What stands around the way of the camera, in the frames of the depth images."""

    def __init__(self, rec, stamps: np.ndarray, part: np.ndarray, error: float = 0.0):
        info, self.part, self.stamps = rec.depth_info, part, stamps
        K = np.array(info.k, float).reshape(3, 3)
        u, v = np.meshgrid(np.arange(0, info.width, 3), np.arange(0, info.height, 3))
        self.ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)
        at = {t: k for k, t in enumerate(stamps)}
        self.points: List[np.ndarray] = [np.zeros((0, 3), np.float32)] * len(stamps)
        for t, depth in rec.depth_images(at):
            z = nearer(depth[::3, ::3], error)
            ok = (z > 0.3) & (z < FAR)
            self.points[at[t]] = (self.ray[ok] * z[ok][:, None]).astype(np.float16)     # 2 mm

    def pieces(self, T: np.ndarray) -> List[np.ndarray]:
        out, first = [], 0
        yaw = np.unwrap(np.arctan2(T[:, 1, 2], T[:, 0, 2]))
        for k in range(1, len(T) + 1):
            if k == len(T) or self.part[k] != self.part[first] or self.stamps[k] - self.stamps[k - 1] > 5 \
                    or np.linalg.norm(np.diff(T[first:k + 1, :2, 3], axis=0), axis=1).sum() > PIECE \
                    or abs(yaw[k] - yaw[first]) > np.radians(CORNER):
                if k - first >= 3:
                    out.append(np.arange(first, k))
                first = k
        return out

    def draw(self, T: np.ndarray, piece: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cells seen from above, and in how many of the images each shows something: 1 if in three or more."""
        cells = []
        for k in piece:
            p = self.points[k].astype(np.float32) @ T[k, :3, :3].T.astype(np.float32) + T[k, :3, 3].astype(np.float32)
            p = p[(p[:, 2] > LOW) & (p[:, 2] < HIGH), :2]
            c, n = np.unique(np.floor(p / CELL).astype(np.int32), axis=0, return_counts=True)
            cells.append(c[n >= 4])
        c, n = np.unique(np.concatenate(cells), axis=0, return_counts=True)
        need = min(3, len(piece))
        return c[n >= 2], np.minimum(n[n >= 2] / need, 1).astype(np.float32)

    def ties(self, T: np.ndarray) -> List[Dict]:
        """Which pieces should move, each as: a, b: their middle images, c: a place in b, Z: the pose of b from a
        that fits best, W: root of its weight for x, y at c and the turn."""
        pieces = self.pieces(T)
        drawn = [self.draw(T, p) for p in pieces]
        middle = [int(p[len(p) // 2]) for p in pieces]
        out = []
        r = int(round(REACH / CELL))
        kernel = torch.exp(-torch.arange(-3, 4, device='cuda').float() ** 2 / (2 * 1.2 ** 2))
        shift = torch.cartesian_prod(*[torch.arange(-r, r + 1, device='cuda')] * 2)
        for i in range(len(pieces)):
            (a, wa) = drawn[i]
            if len(a) < LEAST:
                continue
            lo = a.min(0) - r - 4
            size = a.max(0) + r + 5 - lo
            A = torch.zeros((1, 1, *size.tolist()), device='cuda')
            A[0, 0, a[:, 0] - lo[0], a[:, 1] - lo[1]] = torch.tensor(wa, device='cuda')
            A = torch.nn.functional.conv2d(torch.nn.functional.conv2d(A, kernel[None, None, :, None], padding=(3, 0)),
                                           kernel[None, None, None], padding=(0, 3))[0, 0].clamp(max=1)
            there = torch.nn.functional.max_pool2d(A[None, None], 2 * r + 1, 1, r)[0, 0] > 0.3
            for j in range(i + 1, len(pieces)):
                b, wb = drawn[j]
                if self.part[middle[i]] == self.part[middle[j]] \
                        and self.stamps[pieces[j][0]] - self.stamps[pieces[i][-1]] < LATER or len(b) < LEAST:
                    continue
                if np.any(b.max(0) < lo) or np.any(b.min(0) > lo + size):
                    continue
                ok = np.all((b >= lo) & (b < lo + size), 1)
                q = torch.tensor(b[ok] - lo, device='cuda').long()
                w = torch.tensor(wb[ok], device='cuda')
                both = there[q[:, 0], q[:, 1]]
                q, w = q[both].float() + 0.5, w[both]
                if len(q) < LEAST:
                    continue
                c = (q * w[:, None]).sum(0) / w.sum()
                best = []
                for turn in np.radians(TURNS):
                    R = torch.tensor([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]],
                                     dtype=torch.float32, device='cuda')
                    m = torch.floor((q - c) @ R.T + c).long()
                    k = m[:, None] + shift                          # [dots, shifts, 2]
                    inside = (k >= 0).all(-1) & (k[..., 0] < size[0]) & (k[..., 1] < size[1])
                    k = k[..., 0].clamp(0, int(size[0]) - 1), k[..., 1].clamp(0, int(size[1]) - 1)
                    best.append((A[k] * inside * w[:, None]).sum(0) / w.sum())
                s = torch.stack(best)                               # [turns, shifts]
                top = float(s.max())
                if top < GOOD:
                    continue
                p = torch.exp(-(top - s) / DOUBT)
                p = (p / p.sum()).double().cpu().numpy()
                x = np.concatenate([np.c_[shift.cpu().numpy() * CELL, np.full(len(shift), t)] for t in np.radians(TURNS)])
                p = p.ravel()
                mean = p @ x
                # at the end of the reach: the right place is further away, or this is another post
                if np.abs(x[p.argmax(), :2]).max() > REACH - 0.07:
                    continue
                cov = ((x - mean) * p[:, None]).T @ (x - mean) + np.diag([SURE ** 2, SURE ** 2, 0.01 ** 2])
                c = np.r_[(c.cpu().numpy() + lo) * CELL, 1.0]
                D = np.eye(4)
                D[:2, :2] = [[np.cos(mean[2]), -np.sin(mean[2])], [np.sin(mean[2]), np.cos(mean[2])]]
                D[:3, 3] = c + [mean[0], mean[1], 0] - D[:3, :3] @ c
                out.append({'a': middle[i], 'b': middle[j], 'c': c, 'move': mean, 'cov': cov, 'top': top,
                            'now': float(s[len(TURNS) // 2, len(shift) // 2]), 'n': len(q),
                            'Z': np.linalg.inv(T[middle[i]]) @ D @ T[middle[j]],
                            'W': np.linalg.cholesky(np.linalg.inv(cov)).T})
        return out


def fit(ties: List[Dict]) -> float:
    """Share of what stands upright that is in the same place, where there is a right place."""
    return float(np.mean([t['now'] for t in ties])) if ties else 0.0


def terms(T: np.ndarray, ties: List[Dict], loose: float = 3.0, say: float = SAY):
    """(a, b, Ja, Jb, r) of the ties, weighted: how far b is from where it should be, seen from a.
    loose: those further off than so many times their error lose their say."""
    a, b = np.array([t['a'] for t in ties]), np.array([t['b'] for t in ties])
    Z, W, c = (np.array([t[k] for t in ties]) for k in ('Z', 'W', 'c'))
    there = np.einsum('nij,nj->ni', np.linalg.inv(T[a]), np.c_[c, np.ones(len(c))])     # c from a, and from b
    here = np.einsum('nij,nj->ni', np.linalg.inv(Z), there)
    M = T[b] @ np.linalg.inv(Z) @ np.linalg.inv(T[a])
    r = np.c_[np.einsum('nij,nj->ni', T[b], here)[:, :2] - c[:, :2], np.arctan2(M[:, 1, 0], M[:, 0, 0])]

    def jacobian(R, p):
        C = np.zeros((len(p), 3, 3))
        C[:, 0, 1], C[:, 0, 2], C[:, 1, 2] = -p[:, 2], p[:, 1], -p[:, 0]
        C -= C.transpose(0, 2, 1)
        J = np.zeros((len(p), 3, 6))
        J[:, :2, :3], J[:, :2, 3:], J[:, 2, 3:] = R[:, :2], -(R @ C)[:, :2], R[:, 2]
        return J
    Ja, Jb = -jacobian(T[a][:, :3, :3], there), jacobian(T[b][:, :3, :3], here)
    r = np.einsum('nij,nj->ni', W, r)
    say = say / (1 + (r ** 2).sum(1) / loose ** 2)
    return a, b, W @ Ja * say[:, None, None], W @ Jb * say[:, None, None], r * say[:, None]

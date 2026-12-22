"""Trains the Gaussian splats with gsplat on the GPU.

  * starts from the registered depth images (a dense, metric point cloud) plus COLMAP's points
  * MCMC densification with a fixed budget of splats (--max-splats): predictable GPU memory
    (8 GB laptop GPUs work with 1M) and a predictable size in the browser
  * loss: L1 + SSIM on color, plus the RealSense depth where it measured something; the depth
    keeps flat walls and floors from turning into fog where the images have little texture
  * a learned colour/brightness correction per image for the camera's auto exposure, used only
    in training (the exported splats have the average look)
Everything is in the robot's map frame and metres, the exported PLY as well.
"""

import json
import logging
import math
from pathlib import Path
import time
from typing import Dict, List

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

LOG = logging.getLogger('envrec.train')

SH_C0 = 0.28209479177387814


def rgb_to_sh(rgb):
    return (rgb - 0.5) / SH_C0


class Dataset:
    def __init__(self, ds: Path, downscale: int = 1, holdout_every: int = 25):
        meta = json.loads((ds / 'frames.json').read_text())
        poses = json.loads((ds / 'poses.json').read_text())
        cam = meta['camera']
        self.width, self.height = cam['width'] // downscale, cam['height'] // downscale
        self.K = np.array([[cam['fx'] / downscale, 0, cam['cx'] / downscale],
                           [0, cam['fy'] / downscale, cam['cy'] / downscale], [0, 0, 1]], np.float32)
        self.depth_scale = meta.get('depth_scale', 0.001)
        self.frames = poses['frames']
        self.pose_source = poses['source']
        self.images: List[torch.Tensor] = []
        self.depths: List[torch.Tensor] = []
        self.c2w = []
        for f in self.frames:
            img = cv2.imread(str(ds / 'images' / f'{f["name"]}.jpg'), cv2.IMREAD_COLOR)[..., ::-1]
            if downscale > 1:
                img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
            self.images.append(torch.from_numpy(np.ascontiguousarray(img)))  # uint8 HxWx3 on CPU
            depth = None
            if f.get('depth') and (ds / 'depth' / f['depth']).exists():
                d = cv2.imread(str(ds / 'depth' / f['depth']), cv2.IMREAD_UNCHANGED)
                depth = torch.from_numpy(d.astype(np.float32) * self.depth_scale)
            self.depths.append(depth)
            self.c2w.append(np.array(f['T_world_cam'], np.float32))
        self.c2w = np.stack(self.c2w)
        n = len(self.frames)
        self.test = [i for i in range(n) if holdout_every and i % holdout_every == holdout_every // 2]
        self.train = [i for i in range(n) if i not in self.test] or list(range(n))
        centers = self.c2w[:, :3, 3]
        self.scene_scale = float(max(1.0, np.linalg.norm(centers - centers.mean(0), axis=1).max()) * 1.1)
        LOG.info('%d images %dx%d (%d for evaluation), %d with depth, poses from %s, '
                 'scene radius %.1f m', n, self.width, self.height, len(self.test),
                 sum(d is not None for d in self.depths), self.pose_source, self.scene_scale)

    def points_from_depth(self, ds: Path, max_points: int, voxel: float = 0.02):
        """Back-projects all depth images (every 3rd pixel), keeps one point per 2 cm voxel."""
        meta = json.loads((ds / 'frames.json').read_text())
        dw, dh = meta.get('depth_size') or (0, 0)
        if not dw:
            return np.zeros((0, 3)), np.zeros((0, 3))
        sx, sy = dw / self.width, dh / self.height
        fx, fy, cx, cy = self.K[0, 0] * sx, self.K[1, 1] * sy, self.K[0, 2] * sx, self.K[1, 2] * sy
        v, u = np.mgrid[1:dh:3, 1:dw:3]
        pts, cols = [], []
        for i, depth in enumerate(self.depths):
            if depth is None:
                continue
            z = depth.numpy()[v, u]
            ok = z > 0
            x = (u[ok] - cx) / fx * z[ok]
            y = (v[ok] - cy) / fy * z[ok]
            T = self.c2w[i]
            pts.append((T[:3, :3] @ np.stack([x, y, z[ok]]) + T[:3, 3:4]).T)
            img = self.images[i].numpy()
            iu = np.clip((u[ok] / sx).astype(int), 0, self.width - 1)
            iv = np.clip((v[ok] / sy).astype(int), 0, self.height - 1)
            cols.append(img[iv, iu] / 255.0)
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3))
        pts, cols = np.concatenate(pts), np.concatenate(cols)
        _, keep = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0, return_index=True)
        pts, cols = pts[keep], cols[keep]
        if len(pts) > max_points:
            idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
            pts, cols = pts[idx], cols[idx]
        return pts, cols


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11) -> torch.Tensor:
    """a, b: [B,3,H,W] in 0..1."""
    sigma = 1.5
    g = torch.exp(-(torch.arange(window, device=a.device) - window // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    k = (g[:, None] @ g[None, :]).expand(3, 1, window, window).contiguous()
    blur = lambda x: F.conv2d(x, k, padding=window // 2, groups=3)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    sa = blur(a * a) - mu_a ** 2
    sb = blur(b * b) - mu_b ** 2
    sab = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    return m.mean()


class Trainer:
    def __init__(self, data: Dataset, ds: Path, steps: int = 30000, max_splats: int = 1_000_000,
                 sh_degree: int = 3, depth_weight: float = 0.1, device: str = 'cuda'):
        self.data = data
        self.steps = steps
        self.max_splats = max_splats
        self.sh_degree = sh_degree
        self.depth_weight = depth_weight
        self.device = device

        pts, cols = data.points_from_depth(ds, max_points=min(max_splats // 2, 400_000))
        sparse = np.load(ds / 'points.npz')
        if len(sparse['points']):
            pts = np.concatenate([pts, sparse['points']])
            cols = np.concatenate([cols, sparse['colors'] / 255.0])
        if len(pts) < 1000:
            LOG.warning('Hardly any start points: starting from random points around the cameras')
            c = data.c2w[:, :3, 3]
            pts = np.random.default_rng(0).uniform(c.min(0) - 2, c.max(0) + 2, (100_000, 3))
            cols = np.full_like(pts, 0.5)
        self.bounds = self.estimate_bounds(pts)
        LOG.info('%d start points', len(pts))
        self.init_params(pts, cols)

    @staticmethod
    def estimate_bounds(pts: np.ndarray):
        lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
        return lo - 0.5, hi + 0.5

    def init_params(self, pts: np.ndarray, cols: np.ndarray):
        from gsplat.strategy import MCMCStrategy
        n = len(pts)
        dist, _ = cKDTree(pts).query(pts, k=4)
        scale = np.clip(dist[:, 1:].mean(1), 1e-3, 0.2)
        dev = self.device
        sh_n = (self.sh_degree + 1) ** 2 - 1
        params = {
            'means': torch.tensor(pts, dtype=torch.float32),
            'scales': torch.log(torch.tensor(scale * 0.5, dtype=torch.float32))[:, None].repeat(1, 3),
            'quats': torch.rand(n, 4),
            'opacities': torch.logit(torch.full((n,), 0.5)),
            'sh0': torch.tensor(rgb_to_sh(cols), dtype=torch.float32)[:, None, :],
            'shN': torch.zeros(n, sh_n, 3),
        }
        self.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in params.items()})
        s = self.data.scene_scale
        lrs = {'means': 1.6e-4 * s, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2,
               'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
        self.optimizers = {k: torch.optim.Adam([{'params': self.params[k], 'lr': lr, 'name': k}],
                                               eps=1e-15) for k, lr in lrs.items()}
        self.means_sched = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizers['means'], gamma=0.01 ** (1.0 / self.steps))
        self.strategy = MCMCStrategy(cap_max=self.max_splats, refine_start_iter=500,
                                     refine_stop_iter=int(self.steps * 0.83), refine_every=100)
        self.strategy.check_sanity(self.params, self.optimizers)
        self.strategy_state = self.strategy.initialize_state()
        # exposure / white balance per image: rgb' = A rgb + b
        n_img = len(self.data.frames)
        self.color_A = torch.nn.Parameter(torch.eye(3, device=dev).repeat(n_img, 1, 1))
        self.color_b = torch.nn.Parameter(torch.zeros(n_img, 3, device=dev))
        self.color_opt = torch.optim.Adam([self.color_A, self.color_b], lr=5e-4)
        self.K = torch.tensor(self.data.K, device=dev)

    def render(self, i: int, sh_degree: int, with_depth: bool = True):
        from gsplat import rasterization
        p = self.params
        viewmat = torch.linalg.inv(torch.tensor(self.data.c2w[i], device=self.device))
        renders, alphas, info = rasterization(
            means=p['means'], quats=p['quats'], scales=torch.exp(p['scales']),
            opacities=torch.sigmoid(p['opacities']), colors=torch.cat([p['sh0'], p['shN']], 1),
            viewmats=viewmat[None], Ks=self.K[None], width=self.data.width,
            height=self.data.height, sh_degree=sh_degree, near_plane=0.05, far_plane=100.0,
            render_mode='RGB+ED' if with_depth else 'RGB', packed=False)
        return renders[0], alphas[0], info

    def loss(self, i: int, step: int):
        sh_degree = min(step // 1000, self.sh_degree)
        out, _alpha, info = self.render(i, sh_degree)
        rgb = out[..., :3]
        rgb = (rgb.reshape(-1, 3) @ self.color_A[i].T + self.color_b[i]).reshape(rgb.shape)
        gt = self.data.images[i].to(self.device, non_blocking=True).float() / 255.0
        l1 = (rgb - gt).abs().mean()
        s = ssim(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - s)
        depth_gt = self.data.depths[i]
        if self.depth_weight > 0 and depth_gt is not None:
            d_gt = depth_gt.to(self.device, non_blocking=True)
            d = F.interpolate(out[None, None, ..., 3], size=d_gt.shape, mode='bilinear',
                              align_corners=False)[0, 0]
            mask = d_gt > 0
            if mask.any():
                weight = self.depth_weight * 0.1 ** (step / self.steps)  # strong early, then fine detail from the images
                loss = loss + weight * ((d[mask] - d_gt[mask]).abs() / d_gt[mask]).mean()
        # MCMC regularisers, and keep the colour correction near identity
        loss = loss + 0.01 * torch.sigmoid(self.params['opacities']).mean()
        loss = loss + 0.01 * torch.exp(self.params['scales']).mean()
        loss = loss + 1e-3 * ((self.color_A[i] - torch.eye(3, device=self.device)) ** 2).sum()
        return loss, info, l1, rgb, gt

    def train(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        order: List[int] = []
        start = time.time()
        for step in range(self.steps):
            if not order:
                order = list(rng.permutation(self.data.train))
            i = order.pop()
            loss, info, l1, rgb, gt = self.loss(i, step)
            self.strategy.step_pre_backward(self.params, self.optimizers, self.strategy_state, step, info)
            loss.backward()
            for opt in self.optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            self.color_opt.step()
            self.color_opt.zero_grad(set_to_none=True)
            self.means_sched.step()
            self.strategy.step_post_backward(self.params, self.optimizers, self.strategy_state, step,
                                             info, lr=self.means_sched.get_last_lr()[0])
            if step % 500 == 0 or step == self.steps - 1:
                with torch.no_grad():
                    psnr = -10 * math.log10(max(F.mse_loss(rgb, gt).item(), 1e-10))
                done = (step + 1) / self.steps
                elapsed = time.time() - start
                eta = elapsed / done * (1 - done)
                mem = torch.cuda.max_memory_allocated() / 1e9 if self.device == 'cuda' else 0
                LOG.info('step %5d/%d  loss %.4f  psnr %.1f  splats %7d  %.1f it/s  GPU %.1f GB  '
                         'left %d min', step, self.steps, loss.item(), psnr, len(self.params['means']),
                         (step + 1) / max(elapsed, 1e-6), mem, eta / 60)
        self.train_time = time.time() - start

    @torch.no_grad()
    def evaluate(self) -> Dict:
        if not self.data.test:
            return {}
        psnrs = []
        for i in self.data.test:
            out, _, _ = self.render(i, self.sh_degree, with_depth=False)
            gt = self.data.images[i].to(self.device).float() / 255.0
            psnrs.append(-10 * math.log10(max(F.mse_loss(out.clamp(0, 1), gt).item(), 1e-10)))
        result = {'psnr_test': float(np.mean(psnrs)), 'test_images': len(psnrs)}
        LOG.info('Evaluation on %d unseen images: PSNR %.2f dB', len(psnrs), result['psnr_test'])
        return result

    @torch.no_grad()
    def preview(self, path: Path, width: int = 480):
        """Thumbnail for the web UI: the training view with the most of the scene in front."""
        centers = self.data.c2w[:, :3, 3]
        axes = self.data.c2w[:, :3, 2]
        i = int(np.argmax(((centers.mean(0) - centers) * axes).sum(1)))
        out, _, _ = self.render(i, self.sh_degree, with_depth=False)
        img = (out.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
        h = int(img.shape[0] * width / img.shape[1])
        cv2.imwrite(str(path), cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

    def splats(self) -> Dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy() for k, v in self.params.items()}

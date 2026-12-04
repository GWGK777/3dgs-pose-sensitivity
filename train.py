# -*- coding: utf-8 -*-
"""
训练一次 3DGS 模型并存盘
========================
方向 1 与方向 2 共用这个模型：方向 2 是「训一次、渲多次」，改位姿重渲只要 0.02 秒，
训练却要 78 秒，所以先把它存下来。

用法：
    python train.py
    POSE_MODEL=path/to/model.npz python train.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import time
import numpy as np
import torch
import gsmini as G

OUT_NPZ = os.environ.get("POSE_MODEL", os.path.join(HERE, "data", "pose_model.npz"))
ITERS = 1200
N_TEST = 4


def train_one_time():
    """训练 3DGS，返回所有需要存的东西"""
    imgs, poses = G.make_dataset()
    n_view = len(imgs)
    n_train = n_view - N_TEST
    print("数据 %d 张 %dx%d，训练 %d 张，留出 %d 张"
          % (n_view, G.RES, G.RES, n_train, N_TEST))

    xyz, scale, quat, opac, rgb = G.init_gaussians()
    print("初始高斯 %d 个" % len(xyz))

    gt = [torch.tensor(imgs[i], device=G.DEV) for i in range(n_view)]
    Rt = [(torch.tensor(poses[i][0], device=G.DEV),
           torch.tensor(poses[i][1], device=G.DEV))
          for i in range(n_view)]

    groups = [{"params": [xyz],   "lr": 1.6e-3},
              {"params": [scale], "lr": 5e-3},
              {"params": [quat],  "lr": 1e-3},
              {"params": [opac],  "lr": 5e-2},
              {"params": [rgb],   "lr": 2.5e-3}]
    opt = torch.optim.Adam(groups, eps=1e-15)

    t0 = time.time()
    for it in range(ITERS):
        i = int(np.random.choice(n_train))
        C, _ = G.render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
        loss = 0.8 * (C - gt[i]).abs().mean() + 0.2 * ((C - gt[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            scale.data.clamp_(-6.0, -1.8)
        if (it + 1) % 300 == 0:
            print("  iter %4d  loss %.5f  用时 %.0fs" % (it + 1, loss.item(), time.time() - t0))

    def psnr_gt(idx):
        vals = []
        with torch.no_grad():
            for i in idx:
                C, _ = G.render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
                mse = ((C.clamp(0, 1) - gt[i]) ** 2).mean().item()
                vals.append(10 * np.log10(1 / max(mse, 1e-10)))
        return float(np.mean(vals))

    print("训练集 PSNR %.2f dB    留出 PSNR %.2f dB"
          % (psnr_gt(range(n_train)), psnr_gt(range(n_train, n_view))))
    return xyz, scale, quat, opac, rgb, imgs, poses


def save_model(xyz, scale, quat, opac, rgb, imgs, poses):
    os.makedirs(os.path.dirname(os.path.abspath(OUT_NPZ)), exist_ok=True)
    np.savez(OUT_NPZ,
             xyz=xyz.detach().cpu().numpy(),
             scale=scale.detach().cpu().numpy(),
             quat=quat.detach().cpu().numpy(),
             opac=opac.detach().cpu().numpy(),
             rgb=rgb.detach().cpu().numpy(),
             imgs=imgs,
             R=np.stack([p[0] for p in poses]),
             t=np.stack([p[1] for p in poses]))
    print("已保存 ->", OUT_NPZ)


def main():
    xyz, scale, quat, opac, rgb, imgs, poses = train_one_time()
    save_model(xyz, scale, quat, opac, rgb, imgs, poses)


if __name__ == "__main__":
    main()

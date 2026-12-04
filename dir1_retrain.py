# -*- coding: utf-8 -*-
"""
方向 1：训练用的位姿就带误差，看重建能有多好
============================================
方向 2 是「模型训好了，测试时把相机转歪」——测的是敏感度上界。
方向 1 是「训练时相机就是歪的，看能不能学回来」——测的是真实重建质量。

关键设计：每帧训练相机的扰动必须【各自独立】，用不同的随机轴。
如果所有帧用同一个扰动，那是共模误差；模型有可能把它吸进高斯参数里，
曲线会偏平，不能代表真实 SLAM 的情况。所以额外跑一个 shared 对照。

用法：
    python dir1_retrain.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import time
import numpy as np
import torch
import gsmini as G

ITERS = 1200
N_TEST = 4
SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
CSV = os.path.join(HERE, "results", "dir1_sweep.csv")


def rodrigues(axis, deg):
    """任意轴 axis 转 deg 度的旋转矩阵（罗德里格斯公式）"""
    u = axis / np.linalg.norm(axis)
    th = np.deg2rad(deg)
    K = np.array([[0.0, -u[2], u[1]],
                  [u[2], 0.0, -u[0]],
                  [-u[1], u[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def run_one(sigma, mode="indep", seed=0):
    """用带 sigma 度误差的位姿训练一次，返回 GT 位姿下的留出 PSNR"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    imgs, poses = G.make_dataset()
    n_view = len(imgs)
    n_train = n_view - N_TEST

    shared_axis = np.random.randn(3)
    R_tr, t_tr = [], []
    for i in range(n_train):
        axis = shared_axis if mode == "shared" else np.random.randn(3)
        D = rodrigues(axis, sigma)
        R_tr.append(D @ poses[i][0])
        t_tr.append(D @ poses[i][1])

    xyz, scale, quat, opac, rgb = G.init_gaussians()
    gt = [torch.tensor(imgs[i], device=G.DEV) for i in range(n_view)]
    Rg = [(torch.tensor(poses[i][0], device=G.DEV, dtype=torch.float32),
           torch.tensor(poses[i][1], device=G.DEV, dtype=torch.float32))
          for i in range(n_view)]
    Rp = [(torch.tensor(R_tr[i], device=G.DEV, dtype=torch.float32),
           torch.tensor(t_tr[i], device=G.DEV, dtype=torch.float32))
          for i in range(n_train)]

    groups = [{"params": [xyz], "lr": 1.6e-3},
              {"params": [scale], "lr": 5e-3},
              {"params": [quat], "lr": 1e-3},
              {"params": [opac], "lr": 5e-2},
              {"params": [rgb], "lr": 2.5e-3}]
    opt = torch.optim.Adam(groups, eps=1e-15)

    t0 = time.time()
    for it in range(ITERS):
        i = int(np.random.choice(n_train))
        C, _ = G.render(xyz, scale, quat, opac, rgb, Rp[i][0], Rp[i][1])
        loss = 0.8 * (C - gt[i]).abs().mean() + 0.2 * ((C - gt[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            scale.data.clamp_(-6.0, -1.8)

    with torch.no_grad():
        vals = []
        for i in range(n_train, n_view):
            C, _ = G.render(xyz, scale, quat, opac, rgb, Rg[i][0], Rg[i][1])
            mse = ((C.clamp(0, 1) - gt[i]) ** 2).mean().item()
            vals.append(10 * np.log10(1 / max(mse, 1e-10)))
    return float(np.mean(vals)), time.time() - t0


def main():
    rows = []
    base = None
    for s in SIGMAS:
        p, dt = run_one(s, "indep")
        if base is None:
            base = p
        rows.append((s, p))
        print("  每帧独立扰动 %5.2f 度 -> 留出 PSNR %6.2f dB (%+.2f)  训练 %.0fs"
              % (s, p, p - base, dt), flush=True)

    p_shared, dt = run_one(2.0, "shared")
    print("  [对照] 全部帧同一个 2 度扰动 -> %6.2f dB  训练 %.0fs" % (p_shared, dt), flush=True)

    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    with open(CSV, "w", encoding="utf-8") as f:
        f.write("mode,deg,psnr\n")
        for s, p in rows:
            f.write("indep,%.4f,%.4f\n" % (s, p))
        f.write("shared,2.0000,%.4f\n" % p_shared)
    print("表格已存 " + CSV, flush=True)


if __name__ == "__main__":
    main()

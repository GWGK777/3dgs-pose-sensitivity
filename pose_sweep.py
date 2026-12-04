# -*- coding: utf-8 -*-
"""
方向 2：固定模型，扰动测试位姿，看 PSNR 掉多少
==============================================
测的是「敏感度上界」：模型不动，只把相机转歪一点点，再渲染同一张图。

用法：
    python train.py          # 先产 data/pose_model.npz
    python pose_sweep.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
import gsmini as G

NPZ = os.environ.get("POSE_MODEL", os.path.join(HERE, "data", "pose_model.npz"))
N_TEST = 4


def rot_y(deg):
    """绕 y 轴转 deg 度的 3x3 旋转矩阵"""
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


def load_model():
    d = np.load(NPZ)
    T = lambda k: torch.tensor(d[k], device=G.DEV)
    return (T("xyz"), T("scale"), T("quat"), T("opac"), T("rgb"),
            d["imgs"], d["R"], d["t"])


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def render_psnr(xyz, scale, quat, opac, rgb, Rv, tv, gt):
    with torch.no_grad():
        C, _ = G.render(xyz, scale, quat, opac, rgb,
                        torch.tensor(Rv, device=G.DEV, dtype=torch.float32),
                        torch.tensor(tv, device=G.DEV, dtype=torch.float32))
    return psnr(C.clamp(0, 1), torch.tensor(gt, device=G.DEV, dtype=torch.float32))


def main():
    xyz, scale, quat, opac, rgb, imgs, R, t = load_model()
    n = len(R)
    test_idx = list(range(n - N_TEST, n))

    vals = [render_psnr(xyz, scale, quat, opac, rgb, R[i], t[i], imgs[i]) for i in test_idx]
    base = float(np.mean(vals))
    print("基线（真值位姿）留出 %d 张，平均 PSNR = %.2f dB" % (N_TEST, base))
    print()

    print("旋转扰动（绕相机自身 y 轴转，相机位置不动）")
    print("  %-10s %-12s %s" % ("转角", "PSNR", "掉了多少"))
    print("  " + "-" * 40)
    for deg in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        D = rot_y(deg)
        vals = []
        for i in test_idx:
            R2 = D @ R[i]
            t2 = D @ t[i]
            vals.append(render_psnr(xyz, scale, quat, opac, rgb, R2, t2, imgs[i]))
        p = float(np.mean(vals))
        print("  %-10s %-12s %s" % ("%.2f 度" % deg, "%.2f dB" % p, "%+.2f dB" % (p - base)))
    print()

    print("平移扰动（沿相机自身 x 轴推）")
    print("  %-10s %-12s %s" % ("位移", "PSNR", "掉了多少"))
    print("  " + "-" * 40)
    for dist in [0.005, 0.01, 0.02, 0.05, 0.10]:
        vals = []
        for i in test_idx:
            t2 = t[i] + np.array([dist, 0.0, 0.0])
            vals.append(render_psnr(xyz, scale, quat, opac, rgb, R[i], t2, imgs[i]))
        p = float(np.mean(vals))
        print("  %-10s %-12s %s" % ("%.3f 米" % dist, "%.2f dB" % p, "%+.2f dB" % (p - base)))


if __name__ == "__main__":
    main()

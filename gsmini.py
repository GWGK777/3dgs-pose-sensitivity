# -*- coding: utf-8 -*-
r"""
手写最小 3D Gaussian Splatting（3DGS）
==========================================
论文：3D Gaussian Splatting for Real-Time Radiance Field Rendering (2308.04079)
这里把三个核心自己实现：
  1) 显式表示：N 个 3D 高斯，每个 = 位置(3) + 尺度(3) + 旋转四元数(4) + 不透明度(1) + 颜色(3)
  2) 可微投影（EWA splatting）：Sigma3D = R S S^T R^T  ->  Sigma2D = J W Sigma W^T J^T
  3) 可微光栅化：按深度排序后 alpha 混合（前到后），含简化版自适应密度控制（clone/split/prune）
对比：同样场景下 NeRF 用了 154 秒 / 22.19 dB（见 W6），这里看 3DGS 的速度与质量。
本文件只提供渲染原语（make_dataset / init_gaussians / render），
训练与评测脚本见 train.py / pose_sweep.py / dir1_retrain.py。

运行：
    python gsmini.py          # 完整训练（2500 迭代）
    python gsmini.py quick    # 冒烟测试
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

RES, F = 64, 90.0
CAM_R = 2.0
BACKGROUND = 0.95

# ------------------------------------------------------------------ 数据（同 NeRF 那套，方便对比）
def look_at(eye, target=np.zeros(3), up=np.array([0.0, 1.0, 0.0])):
    z = target - eye; z = z / np.linalg.norm(z)
    x = np.cross(up, z); x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    return R, -R @ eye

def make_dataset(n_view=28):
    yy, xx = np.mgrid[0:RES, 0:RES].astype(np.float32)
    dirs_cam = np.stack([(xx - RES / 2 + .5) / F, (yy - RES / 2 + .5) / F, np.ones_like(xx)], -1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    imgs, poses = [], []
    light = np.array([0.5, 0.7, 0.5]); light /= np.linalg.norm(light)
    for vi in range(n_view):
        a = 2 * np.pi * vi / n_view
        eye = np.array([CAM_R * np.cos(a), 0.45, CAM_R * np.sin(a)])
        R, t = look_at(eye)
        d_world = dirs_cam @ R
        b = 2 * np.sum(d_world * eye, axis=-1); cc = float(eye @ eye) - 0.25
        disc = b * b - 4 * cc
        hit = disc > 0
        s = np.where(hit, (-b + np.sqrt(np.maximum(disc, 0))) / 2, 0.0)
        P = eye[None, None, :] + s[..., None] * d_world
        n = P / 0.5
        lon = np.arctan2(P[..., 2], P[..., 0]); lat = np.arcsin(np.clip(n[..., 1], -1, 1))
        chk = ((np.floor((lon + np.pi) / (2 * np.pi) * 10) + np.floor((lat + np.pi / 2) / np.pi * 6)) % 2)
        base_c = np.stack([0.85 - 0.5 * chk, 0.25 + 0.55 * chk, 0.35 + 0.3 * chk], -1)
        vd = -d_world; h = vd + light; h /= np.linalg.norm(h, axis=-1, keepdims=True)
        spec = np.clip(np.sum(n * h, -1), 0, 1) ** 40 * 0.7
        lam = np.clip(np.sum(n * light, -1), 0, 1)
        rgb = base_c * (0.25 + 0.75 * lam[..., None]) + spec[..., None]
        img = np.where(hit[..., None], rgb, BACKGROUND)
        imgs.append(np.clip(img, 0, 1).astype(np.float32))
        poses.append((R.astype(np.float32), t.astype(np.float32), eye.astype(np.float32)))
    return np.stack(imgs), poses

# ------------------------------------------------------------------ 高斯工具
def quat_to_R(q):
    """q = (w, x, y, z) -> 旋转矩阵 (N,3,3)"""
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(-1, 3, 3)

def init_gaussians(n_surface=3000, n_volume=300):
    """模拟一份 SfM 稀疏点云，并打破"各向同性"退化：
       球面附近撒点 + 少量包围盒内随机点（低不透明度）
       尺度**逐轴不同**、旋转**随机** —— 否则 Sigma = s^2 I 与旋转无关，四元数梯度恒为 0，永远学不出朝向。
       （工业实现用"到最近 3 个点的平均距离"初始化尺度；论文也是各向同性起步，靠 30k 次迭代慢慢破对称。）"""
    rng = np.random.default_rng(0)
    v = rng.normal(size=(n_surface, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    pts_s = v * (0.5 + rng.normal(0, 0.01, (n_surface, 1)))
    pts_v = rng.uniform(-0.6, 0.6, (n_volume, 3))
    xyz = np.concatenate([pts_s, pts_v], 0).astype(np.float32)
    N = len(xyz)
    # 尺度：逐轴不同的对数正态（各向异性）
    sc = (np.log(0.028) + rng.normal(0, 0.45, (N, 3))).astype(np.float32)
    # 旋转：随机小四元数，打破对称
    q = rng.normal(0, 0.25, (N, 4)); q[:, 0] += 1.0
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    op = np.full(N, -1.0, np.float32); op[n_surface:] = -3.0            # 体积里的点给低不透明度
    lon = np.arctan2(xyz[:, 2], xyz[:, 0]); lat = np.arcsin(np.clip(xyz[:, 1] / 0.5, -1, 1))
    chk = ((np.floor((lon + np.pi) / (2 * np.pi) * 10) + np.floor((lat + np.pi / 2) / np.pi * 6)) % 2)
    col = np.stack([0.85 - 0.5 * chk, 0.25 + 0.55 * chk, 0.35 + 0.3 * chk], -1).astype(np.float32)
    return (torch.tensor(xyz, device=DEV, requires_grad=True),
            torch.tensor(sc, device=DEV, requires_grad=True),
            torch.tensor(q, device=DEV, requires_grad=True),
            torch.tensor(op, device=DEV, requires_grad=True),
            torch.tensor(col, device=DEV, requires_grad=True))

# ------------------------------------------------------------------ 可微光栅化
def render(xyz, scale, quat, opac_logit, rgb, R_view, t_view, chunk=1024, bg=BACKGROUND):
    """把所有高斯按深度排序后，前到后 alpha 混合出整张图与深度"""
    R = quat_to_R(quat)
    S = torch.exp(scale)
    Sigma = R @ torch.diag_embed(S * S) @ R.transpose(1, 2)          # (N,3,3) 世界系协方差
    mu_c = xyz @ R_view.T + t_view                                   # 相机系
    z = mu_c[:, 2]
    vis = z > 0.2
    # --- 投影均值 ---
    u = F * mu_c[:, 0] / z.clamp(min=1e-6) + RES / 2 - 0.5
    v_ = F * mu_c[:, 1] / z.clamp(min=1e-6) + RES / 2 - 0.5
    # --- 投影协方差：Sigma_cam = W Sigma W^T ; Sigma_2D = J Sigma_cam J^T ---
    Sig_c = R_view @ Sigma @ R_view.T
    inv_z = 1.0 / z.clamp(min=1e-6)
    J = torch.zeros(len(xyz), 2, 3, device=DEV)
    J[:, 0, 0] = F * inv_z; J[:, 1, 1] = F * inv_z
    J[:, 0, 2] = -F * mu_c[:, 0] * inv_z ** 2
    J[:, 1, 2] = -F * mu_c[:, 1] * inv_z ** 2
    Sig2 = J @ Sig_c @ J.transpose(1, 2)
    Sig2[:, 0, 0] += 0.3; Sig2[:, 1, 1] += 0.3                        # 加一个小 epsilon 稳定
    det = Sig2[:, 0, 0] * Sig2[:, 1, 1] - Sig2[:, 0, 1] * Sig2[:, 1, 0]
    ok = (det > 1e-9) & vis
    inv_det = 1.0 / det.clamp(min=1e-9)
    a11 = Sig2[:, 1, 1] * inv_det
    a22 = Sig2[:, 0, 0] * inv_det
    a12 = -Sig2[:, 0, 1] * inv_det
    # --- 深度排序（全局排序，简化版；论文是按 tile 排序）---
    order = torch.argsort(z)
    ok = ok[order]
    u, v_, z = u[order], v_[order], z[order]
    a11, a22, a12 = a11[order], a22[order], a12[order]
    col = rgb[order]
    alp0 = torch.sigmoid(opac_logit)[order] * ok.float()
    pix = torch.stack(torch.meshgrid(torch.arange(RES, device=DEV, dtype=torch.float32),
                                     torch.arange(RES, device=DEV, dtype=torch.float32),
                                     indexing="ij")[::-1], -1).reshape(-1, 2)
    C = torch.zeros(pix.shape[0], 3, device=DEV)
    D = torch.zeros(pix.shape[0], device=DEV)
    for st in range(0, pix.shape[0], chunk):
        p = pix[st:st + chunk]
        dx = p[:, None, 0] - u[None, :]
        dy = p[:, None, 1] - v_[None, :]
        power = -0.5 * (a11[None, :] * dx * dx + a22[None, :] * dy * dy + 2 * a12[None, :] * dx * dy)
        alpha = (alp0[None, :] * torch.exp(power)).clamp(0, 0.99)     # (Pc, N)
        keep = power > -4.5                                           # 只保留 3 sigma 内
        alpha = alpha * keep
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-6], 1), 1)[:, :-1]
        w = alpha * T                                                 # (Pc, N)
        C[st:st + chunk] = (w[..., None] * col[None, :, :]).sum(1) + (1 - w.sum(1, keepdim=True)) * bg
        D[st:st + chunk] = (w * z[None, :]).sum(1)
    return C.reshape(RES, RES, 3), D.reshape(RES, RES)

# ------------------------------------------------------------------ 训练
def main(quick=False):
    iters = 40 if quick else 2500
    print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    imgs, poses = make_dataset()
    n_test = 4
    tr = np.arange(len(imgs) - n_test); te = np.arange(len(imgs) - n_test, len(imgs))
    print("数据 %d 张 %dx%d（%d 训练 / %d 留出）" % (len(imgs), RES, RES, len(tr), n_test))
    xyz, scale, quat, opac, rgb = init_gaussians()
    N0 = len(xyz)
    print("初始高斯 %d 个（模拟 SfM 稀疏点云）" % N0)
    groups = [{"params": [xyz], "lr": 1.6e-3}, {"params": [scale], "lr": 5e-3},
              {"params": [quat], "lr": 1e-3}, {"params": [opac], "lr": 5e-2}, {"params": [rgb], "lr": 2.5e-3}]
    opt = torch.optim.Adam(groups, eps=1e-15)
    gt_t = [torch.tensor(imgs[i], device=DEV) for i in range(len(imgs))]
    Rt = [(torch.tensor(poses[i][0], device=DEV), torch.tensor(poses[i][1], device=DEV)) for i in range(len(imgs))]

    def psnr(idx):
        out = []
        with torch.no_grad():
            for i in idx:
                C, _ = render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
                mse = ((C.clamp(0, 1) - gt_t[i]) ** 2).mean().item()
                out.append(10 * np.log10(1 / max(mse, 1e-10)))
        return float(np.mean(out))

    t0 = time.time(); hist = []
    for it in range(iters):
        i = int(np.random.choice(tr))
        C, _ = render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
        loss = 0.8 * (C - gt_t[i]).abs().mean() + 0.2 * ((C - gt_t[i]) ** 2).mean()   # 论文: 0.8*L1 + 0.2*D-SSIM
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            scale.data.clamp_(-6.0, -1.8)          # sigma 限制在 [0.0025, 0.165]，别让它糊成大色块
        if (it + 1) % 250 == 0 or it == 0:
            p = psnr(te); hist.append((it + 1, p, float(loss), len(xyz)))
            print("  iter %4d  L1 %.5f  留出 PSNR %.2f dB  高斯 %d  用时 %.0fs" % (it + 1, loss.item(), p, len(xyz), time.time() - t0))
        if not quick and (it + 1) % 300 == 0 and (it + 1) <= iters - 300:
            with torch.no_grad():
                n_before = len(xyz)
                gmag = xyz.grad.norm(dim=1) if xyz.grad is not None else torch.zeros(n_before, device=DEV)
                op = torch.sigmoid(opac)
                # (a) 剪枝：按不透明度（论文: < 0.005）
                sel = torch.nonzero(op > 0.005).squeeze(1)
                if len(sel) < 200:
                    sel = torch.arange(n_before, device=DEV)
                xyz = xyz[sel].detach().requires_grad_(True)
                scale = scale[sel].detach().requires_grad_(True)
                quat = quat[sel].detach().requires_grad_(True)
                opac = opac[sel].detach().requires_grad_(True)
                rgb = rgb[sel].detach().requires_grad_(True)
                gmag = gmag[sel]
                # (b) clone / split：梯度大的地方（= 没建好）补高斯
                k = max(1, int(0.1 * len(xyz)))
                top = torch.topk(gmag, k).indices
                smax = torch.exp(scale[top]).max(1).values
                clone_idx = top[smax < 0.05]          # 高斯太小 -> 直接复制
                split_idx = top[smax >= 0.05]         # 高斯太大 -> 一分为二、尺度变小
                add_xyz, add_scale, srcs = [], [], []
                for src, ds in ((clone_idx, 0.0), (split_idx, -0.7)):
                    if len(src) == 0:
                        continue
                    add_xyz.append(xyz[src] + torch.randn(len(src), 3, device=DEV) * 0.005)
                    add_scale.append(scale[src] + ds)
                    srcs.append(src)
                if add_xyz and len(xyz) < 15000:
                    srcs = torch.cat(srcs)
                    xyz = torch.cat([xyz, torch.cat(add_xyz)]).detach().requires_grad_(True)
                    scale = torch.cat([scale, torch.cat(add_scale)]).detach().requires_grad_(True)
                    quat = torch.cat([quat, quat[srcs]]).detach().requires_grad_(True)
                    opac = torch.cat([opac, opac[srcs]]).detach().requires_grad_(True)
                    rgb = torch.cat([rgb, rgb[srcs]]).detach().requires_grad_(True)
                groups = [{"params": [xyz], "lr": 1.6e-3}, {"params": [scale], "lr": 2e-3},
                          {"params": [quat], "lr": 1e-3}, {"params": [opac], "lr": 5e-2}, {"params": [rgb], "lr": 2.5e-3}]
                opt = torch.optim.Adam(groups, eps=1e-15)
                print("    [密度控制] %d -> %d 个高斯" % (n_before, len(xyz)))
    p = psnr(te)
    print("训练结束：%d 迭代，留出 PSNR = %.2f dB，高斯 %d 个，总用时 %.0fs" % (it + 1, p, len(xyz), time.time() - t0))

    # ---- 渲染速度 ----
    with torch.no_grad():
        for _ in range(3):
            render(xyz, scale, quat, opac, rgb, Rt[0][0], Rt[0][1])
        t1 = time.time()
        for _ in range(30):
            render(xyz, scale, quat, opac, rgb, Rt[0][0], Rt[0][1])
        ms = (time.time() - t1) / 30 * 1000
    print("渲染速度：%.1f ms/帧（%dx%d，%.0f FPS，纯 PyTorch 实现）" % (ms, RES, RES, 1000 / ms))

    # ---- 出图 ----
    rows = []
    with torch.no_grad():
        for k, i in enumerate(te):
            C, _ = render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
            rows.append((imgs[i], C.clamp(0, 1).cpu().numpy()))
    fig, axes = plt.subplots(2, len(rows), figsize=(2.3 * len(rows), 5))
    for k, (gt, pr) in enumerate(rows):
        axes[0, k].imshow(gt); axes[0, k].set_title("GT %d" % k, fontsize=9); axes[0, k].axis("off")
        axes[1, k].imshow(pr); axes[1, k].set_title("%.1f dB" % (10 * np.log10(1 / max(((pr - gt) ** 2).mean(), 1e-10))), fontsize=9); axes[1, k].axis("off")
    fig.suptitle("hand-written 3DGS: test views (PSNR %.2f dB, %d Gaussians)" % (p, len(xyz)))
    fig.tight_layout(); fig.savefig("gs_result.png", dpi=130)
    print("已保存 gs_result.png")

    with torch.no_grad():
        vw = cv2.VideoWriter("gs_orbit.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (RES * 4, RES * 2))
        for i in range(len(imgs)):
            C, _ = render(xyz, scale, quat, opac, rgb, Rt[i][0], Rt[i][1])
            fr = (C.clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
            gt = (imgs[i][:, :, ::-1] * 255).astype(np.uint8)
            vw.write(cv2.resize(np.concatenate([gt, fr], 1), (RES * 4, RES * 2), interpolation=cv2.INTER_NEAREST))
        vw.release()
    print("已保存 gs_orbit.mp4（左=真值，右=3DGS）")
    with open("gs_history.csv", "w", encoding="utf-8") as fp:
        fp.write("iter,psnr_db,loss,n_gaussians\n")
        for a, b, c, d in hist:
            fp.write("%d,%.3f,%.6f,%d\n" % (a, b, c, d))

if __name__ == "__main__":
    main(quick=(len(sys.argv) > 1 and sys.argv[1] == "quick"))

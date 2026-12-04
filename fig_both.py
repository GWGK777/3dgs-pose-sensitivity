# -*- coding: utf-8 -*-
"""
方向 1 vs 方向 2 核心结论图
===========================
左图：绝对 PSNR
右图：相对各自基线的落差（去掉训练随机性造成的 0.50 dB 偏移）

用法：
    python fig_both.py     # 只画图，不训练；数据是硬编码的实测值
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(HERE, "figures", "pose_curve_both.png")

D2_DEG  = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
D2_PSNR = np.array([19.85, 19.62, 18.76, 16.71, 13.88, 10.84])
D1_DEG  = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
D1_PSNR = np.array([20.35, 19.95, 19.57, 18.49, 16.68, 13.76])
SHARED_2DEG = 14.53


def main():
    d1 = D1_PSNR - D1_PSNR[0]
    d2 = D2_PSNR - D2_PSNR[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    ax1.plot(D2_DEG, D2_PSNR, "o-", color="#c0392b", lw=2.2, ms=7,
             label="方向 2：只扰动测试位姿（敏感度上界）")
    ax1.plot(D1_DEG, D1_PSNR, "s-", color="#2471a3", lw=2.2, ms=7,
             label="方向 1：训练位姿带误差并重训（真实质量）")
    ax1.plot([2.0], [SHARED_2DEG], "*", color="#7d3c98", ms=18,
             label="对照：全部帧共用一个 2 度扰动")
    ax1.axhline(D2_PSNR[0], ls="--", color="gray", lw=1, alpha=0.6)
    for d, p in zip(D2_DEG, D2_PSNR):
        if d >= 1.0:
            ax1.annotate("%.1f" % p, (d, p), textcoords="offset points",
                         xytext=(6, 7), fontsize=8, color="#c0392b")
    for d, p in zip(D1_DEG, D1_PSNR):
        if d >= 1.0:
            ax1.annotate("%.1f" % p, (d, p), textcoords="offset points",
                         xytext=(6, -15), fontsize=8, color="#2471a3")
    ax1.set_xlabel("位姿扰动强度（度）")
    ax1.set_ylabel("留出视角 PSNR（dB）")
    ax1.set_title("绝对 PSNR（两条基线差 0.50 dB = 训练随机性）")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5)
    ax1.set_ylim(8, 22)

    ax2.plot(D2_DEG, d2, "o-", color="#c0392b", lw=2.2, ms=7, label="方向 2（不重训）")
    ax2.plot(D1_DEG, d1, "s-", color="#2471a3", lw=2.2, ms=7, label="方向 1（重训）")
    ax2.fill_between(D1_DEG, d2, d1, color="#f1c40f", alpha=0.25)
    ax2.annotate("重训补回 2.30 dB", (2.0, (d1[4] + d2[4]) / 2),
                 textcoords="offset points", xytext=(0, 0),
                 fontsize=10, color="#7f6000", ha="center")
    ax2.annotate("重训补回 2.41 dB", (4.0, (d1[5] + d2[5]) / 2),
                 textcoords="offset points", xytext=(0, 18),
                 fontsize=10, color="#7f6000", ha="center")
    ax2.axhline(0, ls="-", color="gray", lw=0.8)
    ax2.set_xlabel("位姿扰动强度（度）")
    ax2.set_ylabel("相对各自基线的落差（dB）")
    ax2.set_title("落差：方向 2 陡，方向 1 平（但没平到 0）")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=150)
    print("核心结论图已存 " + OUT_PNG)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
面波正演: 从 2D Vs 模型生成面波炮集 (deepwave 弹性正演)。

与训练数据生成完全一致:
    Vp = Vs / 0.67, 密度 = 310 * Vp^0.25 (Gardner), 顶部一行零化(自由表面),
    30 炮 / 150 检波器 / 25Hz Ricker / DX=1m / DT=0.002s / NT=500 / PML=20。

用法:
    python forward.py --vel shield_15000.npy --index 0 --out shot_gather.npy
"""
import argparse

import numpy as np
import torch
import deepwave
from deepwave import elastic

DX = 1.0
DT = 0.002
FREQ = 25.0
NT = 500
PEAK_TIME = 0.03
VS_VP = 0.67
PML = 20
N_SHOTS = 30
SOURCE_MARGIN = 5


def gardner_rho(vp):
    return 310.0 * np.asarray(vp, dtype=np.float64) ** 0.25


def build_acquisition(nx, n_shots=N_SHOTS, device='cpu'):
    src = torch.zeros(n_shots, 1, 2, dtype=torch.long, device=device)
    src[:, 0, 1] = torch.linspace(SOURCE_MARGIN, nx - 1 - SOURCE_MARGIN, n_shots).round().long()
    ry = torch.zeros(n_shots, nx, 2, dtype=torch.long, device=device)
    ry[:, :, 1] = torch.arange(nx, device=device).repeat(n_shots, 1)
    amp = deepwave.wavelets.ricker(FREQ, NT, DT, PEAK_TIME).repeat(n_shots, 1, 1).to(device)
    return src, ry, amp


def forward(vs, device='cpu'):
    """从 2D Vs 模型正演面波炮集。

    参数:
        vs: (nz, nx) numpy 数组, 2D 横波速度模型 (如 100x150)
    返回:
        shot_gather: (30, 150, 500) numpy 数组, 30 炮面波记录 (竖向分量 vy)
    """
    vs = torch.as_tensor(vs, dtype=torch.float32, device=device)
    nx = vs.shape[1]
    src, ry, amp = build_acquisition(nx, device=device)

    vp = vs / VS_VP
    rho = torch.tensor(gardner_rho(vp.detach().cpu().numpy()),
                       dtype=torch.float32, device=device)
    # 顶部一行零化 (自由表面)
    mask = torch.ones_like(vs)
    mask[0] = 0.0
    vp = vp * mask
    vs_f = vs * mask
    rho = rho * mask

    lamb, mu, buoyancy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs_f, rho)
    out = elastic(lamb, mu, buoyancy, grid_spacing=DX, dt=DT,
                  source_amplitudes_y=amp, source_locations_y=src,
                  receiver_locations_y=ry,
                  pml_width=[0, PML, PML, PML], pml_freq=FREQ)
    return out.receiver_amplitudes_y.detach().cpu().numpy()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    # ↓↓↓ 数据文件与索引文件路径改成你自己的 (下载后自行填写, 见 README 的 Download 部分) ↓↓↓
    ap.add_argument('--vel', default='', help='速度模型数据集 shield_15000.npy 的路径 (N,100,150)')
    ap.add_argument('--meta', default='', help='索引文件 shield_15000_meta.csv 的路径 (index/family/global_index/n_layers)')
    ap.add_argument('--index', type=int, default=0, help='要正演的速度模型索引')
    ap.add_argument('--out', default='shot_gather.npy')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    vel = np.load(args.vel, mmap_mode='r')
    vs = np.array(vel[args.index], dtype=np.float32)
    shot = forward(vs, device=args.device)
    np.save(args.out, shot)
    print('正演完成 ->', args.out, shot.shape, '(30炮,150道,500时间)')

"""消去平移、尺度、SO(2) 旋转、相位与遍历方向后的有序闭曲线距离。"""

import numpy as np
from .normalization import rotation


def unit_curve(p):
    q = np.asarray(p, dtype=float)
    q = q - q.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(q * q, axis=1)))
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("degenerate curve")
    return q / scale


def periodic_shift(curve, phase):
    """以采样间隔为单位平移带限闭曲线相位，保持 RMS 与频谱。"""
    z = curve[:, 0] + 1j * curve[:, 1]
    shifted = np.fft.ifft(np.fft.fft(z) * np.exp(-2j * np.pi * np.fft.fftfreq(len(z)) * phase))
    return np.c_[shifted.real, shifted.imag]


def align_curves(source, target, fractional=False):
    """在离散循环置换和两个遍历方向中取精确最小值。

    使用 SO(2) 旋转，不含镜像；RMSE 相对目标 RMS 半径计算。
    fractional=True 在最佳离散位移附近优化连续 Fourier 相位。
    返回对齐曲线、RMSE 与变换及置换。
    """
    x, y = unit_curve(source), unit_curve(target)
    if x.shape != y.shape:
        raise ValueError("curves must have matching Nx2 shapes")
    n = len(x)
    best = None
    for reverse in (False, True):
        z = x[::-1] if reverse else x
        variants = np.stack([np.roll(z, k, axis=0) for k in range(n)])
        dot = np.einsum("kni,ni->k", variants, y)
        cross = np.sum(
            variants[:, :, 0] * y[None, :, 1] - variants[:, :, 1] * y[None, :, 0], axis=1
        )
        correlation = np.sqrt(dot * dot + cross * cross)
        k = int(np.argmax(correlation))
        angle = float(np.arctan2(cross[k], dot[k]))
        aligned = variants[k] @ rotation(angle).T
        rmse = float(np.sqrt(np.mean(np.sum((aligned - y) ** 2, axis=1))))
        if best is None or rmse < best[1]:
            best = aligned, rmse, {"angle": angle, "shift": k, "reversed": reverse}
    if fractional:
        from scipy.optimize import minimize_scalar

        info = best[2]
        base = np.roll(x[::-1] if info["reversed"] else x, info["shift"], axis=0)

        def fit(phase):
            z = periodic_shift(base, phase)
            dot = float(np.sum(z * y))
            cross = float(np.sum(z[:, 0] * y[:, 1] - z[:, 1] * y[:, 0]))
            angle = float(np.arctan2(cross, dot))
            aligned = z @ rotation(angle).T
            error = float(np.sqrt(np.mean(np.sum((aligned - y) ** 2, axis=1))))
            return aligned, error, angle

        result = minimize_scalar(
            lambda phase: fit(phase)[1] ** 2,
            bounds=(-0.75, 0.75),
            method="bounded",
            options={"xatol": 1e-5},
        )
        aligned, error, angle = fit(result.x)
        if error < best[1]:
            best = aligned, error, {**info, "angle": angle, "fractional_shift": float(result.x)}
        else:
            best[2]["fractional_shift"] = 0.0
    return best


def shape_error(source, target, fractional=False):
    return align_curves(source, target, fractional)[1]


def invariant_descriptor(curve, harmonics=12):
    """对旋转、循环相位与反向遍历不变的幅度谱。"""
    q = unit_curve(curve)
    z = q[:, 0] + 1j * q[:, 1]
    f = np.fft.fft(z) / len(z)
    pos = np.abs(f[1 : harmonics + 1])
    neg = np.abs(f[-1 : -harmonics - 1 : -1])
    return np.r_[np.maximum(pos, neg), np.minimum(pos, neg)]

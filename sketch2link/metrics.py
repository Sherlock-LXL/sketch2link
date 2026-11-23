"""Ordered closed-curve distance, modulo translation, scale, SO(2), phase and traversal."""
import numpy as np
from .normalization import rotation


def unit_curve(p):
    q = np.asarray(p, dtype=float)
    q = q - q.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(q*q, axis=1)))
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("degenerate curve")
    return q / scale


def periodic_shift(curve, phase):
    """Bandlimited closed-curve phase shift in sample units; preserves RMS and spectrum."""
    z = curve[:, 0] + 1j*curve[:, 1]
    shifted = np.fft.ifft(np.fft.fft(z)*np.exp(-2j*np.pi*np.fft.fftfreq(len(z))*phase))
    return np.c_[shifted.real, shifted.imag]


def align_curves(source, target, fractional=False):
    """Exact minimum over discrete cyclic permutations and both traversal directions.

    Uses SO(2) only (no reflection); RMSE is relative to target RMS radius.
    fractional=True additionally optimizes a continuous Fourier phase around the
    best discrete shift. Returns aligned source, RMSE and transform/permutation.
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
        cross = np.sum(variants[:, :, 0] * y[None, :, 1] -
                       variants[:, :, 1] * y[None, :, 0], axis=1)
        correlation = np.sqrt(dot*dot + cross*cross)
        k = int(np.argmax(correlation))
        angle = float(np.arctan2(cross[k], dot[k]))
        aligned = variants[k] @ rotation(angle).T
        rmse = float(np.sqrt(np.mean(np.sum((aligned - y)**2, axis=1))))
        if best is None or rmse < best[1]:
            best = aligned, rmse, {"angle": angle, "shift": k, "reversed": reverse}
    if fractional:
        from scipy.optimize import minimize_scalar
        info = best[2]
        base = np.roll(x[::-1] if info["reversed"] else x, info["shift"], axis=0)

        def fit(phase):
            z = periodic_shift(base, phase)
            dot = float(np.sum(z*y))
            cross = float(np.sum(z[:, 0]*y[:, 1]-z[:, 1]*y[:, 0]))
            angle = float(np.arctan2(cross, dot))
            aligned = z @ rotation(angle).T
            error = float(np.sqrt(np.mean(np.sum((aligned-y)**2, axis=1))))
            return aligned, error, angle

        result = minimize_scalar(lambda phase: fit(phase)[1]**2,
                                 bounds=(-.75, .75), method="bounded",
                                 options={"xatol": 1e-5})
        aligned, error, angle = fit(result.x)
        if error < best[1]:
            best = aligned, error, {**info, "angle": angle, "fractional_shift": float(result.x)}
        else:
            best[2]["fractional_shift"] = 0.
    return best


def shape_error(source, target, fractional=False):
    return align_curves(source, target, fractional)[1]


def invariant_descriptor(curve, harmonics=12):
    """Magnitude spectrum invariant to rotation, cyclic phase, and reverse traversal."""
    q = unit_curve(curve)
    z = q[:, 0] + 1j * q[:, 1]
    f = np.fft.fft(z) / len(z)
    pos = np.abs(f[1:harmonics+1])
    neg = np.abs(f[-1:-harmonics-1:-1])
    return np.r_[np.maximum(pos, neg), np.minimum(pos, neg)]

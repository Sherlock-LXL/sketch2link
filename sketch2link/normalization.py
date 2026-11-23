"""Geometric normalization; symmetry is explicitly an equivalence class.

Row-vector convention: normalized = (original - center) @ R(angle) / scale.
Start/direction permutations are separate from the invertible spatial transform.
"""
from dataclasses import dataclass, asdict
import numpy as np


class TrajectoryError(ValueError):
    pass


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@dataclass
class Normalization:
    center: list
    scale: float
    angle: float
    start_vertex: int
    reversed: bool
    rotation_ambiguity: str
    pca_anisotropy: float
    warnings: list
    original_point_count: int

    def to_dict(self):
        return asdict(self)

    def normalize(self, points):
        return (np.asarray(points) - self.center) @ rotation(self.angle) / self.scale

    def restore(self, points):
        return np.asarray(points) @ rotation(self.angle).T * self.scale + self.center


def clean_curve(points, outliers="reject"):
    try:
        p = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TrajectoryError("points must be numeric Nx2") from exc
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise TrajectoryError("expected at least three Nx2 points")
    warnings = []
    finite = np.isfinite(p).all(axis=1)
    if not finite.all():
        if finite.mean() < .9 or finite.sum() < 3:
            raise TrajectoryError("too many non-finite points")
        warnings.append("removed_nonfinite_points")
        p = p[finite]
    extent = float(np.linalg.norm(np.ptp(p, axis=0)))
    if extent <= 1e-12:
        raise TrajectoryError("zero-size curve")
    tol = extent * 1e-10
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > tol]
    if not keep.all():
        warnings.append("removed_consecutive_duplicates")
    p = p[keep]
    if len(p) > 1 and np.linalg.norm(p[-1] - p[0]) <= tol:
        p = p[:-1]
    if len(p) < 3:
        raise TrajectoryError("too few distinct points")
    radial = np.linalg.norm(p - np.median(p, axis=0), axis=1)
    med = float(np.median(radial))
    bad = radial > max(8 * med, extent * 1e-6)
    if bad.any():
        if outliers == "drop" and bad.mean() <= .1 and (~bad).sum() >= 3:
            p = p[~bad]
            warnings.append("removed_extreme_outliers")
        else:
            raise TrajectoryError("extreme outlier; inspect input or use outliers='drop'")
    return p, warnings


def resample_closed(points, n=64):
    p = np.asarray(points, dtype=float)
    nxt = np.roll(p, -1, axis=0)
    lengths = np.linalg.norm(nxt - p, axis=1)
    total = lengths.sum()
    if not np.isfinite(total) or total < 1e-12:
        raise TrajectoryError("zero or nonfinite arc length")
    keep = lengths > total * 1e-14
    p, nxt, lengths = p[keep], nxt[keep], lengths[keep]
    cumulative = np.r_[0., np.cumsum(lengths)]
    positions = np.arange(n) * total / n
    idx = np.minimum(np.searchsorted(cumulative, positions, side="right") - 1, len(p) - 1)
    frac = (positions - cumulative[idx]) / lengths[idx]
    return p[idx] + frac[:, None] * (nxt[idx] - p[idx])


def _continuous_moments(p):
    """Exact arclength centroid/covariance of a closed piecewise linear curve."""
    q = np.roll(p, -1, axis=0)
    weights = np.linalg.norm(q - p, axis=1)
    weights /= weights.sum()
    center = np.sum((p + q) * (weights[:, None] / 2), axis=0)
    x, y = p - center, q - center
    cov = (np.einsum("n,ni,nj->ij", weights, x, x) +
           np.einsum("n,ni,nj->ij", weights, y, y)) / 3
    cov += (np.einsum("n,ni,nj->ij", weights, x, y) +
            np.einsum("n,ni,nj->ij", weights, y, x)) / 6
    # Two-node Gauss quadrature integrates the cubic radial skew exactly.
    skew = np.zeros(2)
    for t in (.5 - 1 / (2 * np.sqrt(3)), .5 + 1 / (2 * np.sqrt(3))):
        z = (1 - t) * x + t * y
        skew += np.sum(weights[:, None] * z * (z * z).sum(axis=1)[:, None] / 2, axis=0)
    return center, cov, skew


def _anchor_and_direction(p):
    # A support vertex is independent of where the input sequence begins.
    xmax = p[:, 0].max()
    ties = np.flatnonzero(p[:, 0] >= xmax - 1e-10)
    start = int(ties[np.argmax(p[ties, 1])])
    ordered = np.roll(p, -start, axis=0)
    area2 = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    reverse = bool(area2 < -1e-10)
    if abs(area2) <= 1e-10:
        fwd = resample_closed(ordered)
        rev = resample_closed(np.r_[ordered[:1], ordered[:0:-1]])
        reverse = tuple(np.round(rev, 10).flat) < tuple(np.round(fwd, 10).flat)
    if reverse:
        ordered = np.r_[ordered[:1], ordered[:0:-1]]
    return ordered, start, reverse


def normalize_curve(points, n=64, outliers="reject", circular_tolerance=.02):
    """Return Nx2 points and metadata; ambiguous rotations are NOT asserted unique."""
    try:
        original_count = len(points)
    except TypeError as exc:
        raise TrajectoryError("expected ordered Nx2 points") from exc
    p, warnings = clean_curve(points, outliers)
    center, cov, skew = _continuous_moments(p)
    eigenvalues, axes = np.linalg.eigh(cov)
    if eigenvalues[0] <= eigenvalues[1] * 1e-8:
        raise TrajectoryError("degenerate or nearly collinear curve")
    rms = float(np.sqrt(np.trace(cov)))
    p0 = (p - center) / rms
    anisotropy = float((eigenvalues[1] - eigenvalues[0]) / eigenvalues.sum())
    if anisotropy < circular_tolerance:
        # A near-circle has no robust principal direction. Keep an explicit free angle.
        angles, ambiguity = [0.], "continuous"
        warnings.append("pca_near_circular_orientation_unresolved")
    else:
        axis = axes[:, 1]
        angle = float(np.arctan2(axis[1], axis[0]))
        signed_skew = float(skew @ axis / rms**3)
        if abs(signed_skew) > 1e-4:
            angles = [angle + (np.pi if signed_skew < 0 else 0)]
            ambiguity = "none"
        else:
            # Enumerate both signs; selection is a representative, not a uniqueness proof.
            angles, ambiguity = [angle, angle + np.pi], "twofold"
            warnings.append("pca_sign_unresolved_symmetric_or_low_skew")
    candidates = []
    for angle in angles:
        oriented = p0 @ rotation(angle)
        ordered, start, reverse = _anchor_and_direction(oriented)
        sampled = resample_closed(ordered, n)
        shift = sampled.mean(axis=0)
        scale = float(np.sqrt(np.mean(np.sum((sampled - shift)**2, axis=1))))
        canonical = (sampled - shift) / scale
        candidates.append((tuple(np.round(canonical, 9).flat), canonical,
                           angle, start, reverse, shift, scale))
    _, canonical, angle, start, reverse, shift, scale = min(candidates, key=lambda x: x[0])
    actual_center = center + shift @ rotation(angle).T * rms
    meta = Normalization(actual_center.tolist(), rms * scale,
                         float(np.arctan2(np.sin(angle), np.cos(angle))),
                         start, reverse, ambiguity, anisotropy, warnings, original_count)
    return canonical, meta

"""训练与推理共用的构造式四杆参数编码。"""

import numpy as np
from .kinematics import DOMAIN_MARGIN


def decode_numpy(x):
    x = np.asarray(x)
    a = 0.12 + 0.53 * x[..., 0]
    total_min = 1 + a + DOMAIN_MARGIN
    total = total_min + (3.8 - total_min) * x[..., 1]
    delta = (1 - a - DOMAIN_MARGIN) * x[..., 2]
    return np.stack(
        [
            a,
            (total + delta) / 2,
            (total - delta) / 2,
            -0.5 + 3.3 * x[..., 3],
            -1.4 + 2.8 * x[..., 4],
        ],
        axis=-1,
    )


def encode_numpy(parameters):
    p = np.asarray(parameters)
    a, b, c, u, v = np.moveaxis(p, -1, 0)
    total_min = 1 + a + DOMAIN_MARGIN
    return np.stack(
        [
            (a - 0.12) / 0.53,
            (b + c - total_min) / (3.8 - total_min),
            (b - c) / (1 - a - DOMAIN_MARGIN),
            (u + 0.5) / 3.3,
            (v + 1.4) / 2.8,
        ],
        axis=-1,
    )

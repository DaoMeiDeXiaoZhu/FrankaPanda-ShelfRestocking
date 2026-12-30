"""Differentiable world position of the supermarket Panda's link_tcp site."""

import torch


def tcp_xyz(q: torch.Tensor) -> torch.Tensor:
    """Map (..., 7) arm joint angles in radians to (..., 3) world metres.

    Geometry is from panda_cam_tactile.xml, including the base offset.
    Work backwards from the TCP, rotating a single point into each parent
    frame. The fixed +/-90 degree rotations about X only permute/sign-flip
    Y and Z, so no batch of homogeneous matrices or host tensors is needed.
    """
    if q.ndim == 0 or q.shape[-1] != 7 or not q.is_floating_point():
        raise ValueError("Expected floating point joint positions of shape (..., 7)")
    # Preserve precision for millimetre-scale errors under mixed precision.
    angles = q[..., :6]
    if angles.dtype in (torch.float16, torch.bfloat16):
        angles = angles.float()
    c1, c2, c3, c4, c5, c6 = angles.cos().unbind(-1)
    s1, s2, s3, s4, s5, s6 = angles.sin().unbind(-1)

    # The hand and TCP translate along joint 7's axis, so q7 only affects
    # orientation. In frame 6 the point is (0.088, -reach, 0).
    reach = 0.107 + 0.124
    x5 = 0.088 * c6 + reach * s6
    z5 = 0.088 * s6 - reach * c6

    x4, y4, z4 = c5 * x5 - 0.0825, 0.384 + z5, -s5 * x5
    x3, y3, z3 = 0.0825 + c4 * x4 - s4 * y4, -z4, s4 * x4 + c4 * y4
    x2, y2, z2 = c3 * x3 - s3 * y3, -0.316 - z3, s3 * x3 + c3 * y3
    x1, y1, z1 = c2 * x2 - s2 * y2, z2, -s2 * x2 - c2 * y2
    return torch.stack(
        (-0.28 + c1 * x1 - s1 * y1, s1 * x1 + c1 * y1, 0.333 + z1), dim=-1
    )

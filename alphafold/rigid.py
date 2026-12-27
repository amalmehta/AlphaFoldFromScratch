"""Rigid-body transforms T = (R, t) acting as x -> R x + t."""
import torch


class Rigid:
    def __init__(self, rot, trans):
        self.rot = rot  # [..., 3, 3]
        self.trans = trans  # [..., 3]

    @staticmethod
    def identity(shape, device=None, dtype=torch.float32):
        rot = torch.eye(3, device=device, dtype=dtype).expand(*shape, 3, 3).clone()
        return Rigid(rot, torch.zeros(*shape, 3, device=device, dtype=dtype))

    def __getitem__(self, idx):
        """Index the batch dimensions only."""
        if not isinstance(idx, tuple):
            idx = (idx,)
        return Rigid(self.rot[idx + (slice(None), slice(None))], self.trans[idx + (slice(None),)])

    @property
    def shape(self):
        return self.trans.shape[:-1]

    def compose(self, other):
        return Rigid(self.rot @ other.rot, self.apply(other.trans))

    def apply(self, x):
        return torch.einsum("...ij,...j->...i", self.rot, x) + self.trans

    def invert_apply(self, x):
        return torch.einsum("...ji,...j->...i", self.rot, x - self.trans)

    def invert(self):
        rot_t = self.rot.transpose(-1, -2)
        return Rigid(rot_t, -torch.einsum("...ij,...j->...i", rot_t, self.trans))

    def detach_rot(self):
        return Rigid(self.rot.detach(), self.trans)

    def detach(self):
        return Rigid(self.rot.detach(), self.trans.detach())

    def scale_trans(self, s):
        return Rigid(self.rot, self.trans * s)

    def to_tensor(self):  # [..., 4, 4]
        bottom = torch.zeros(*self.shape, 1, 4, dtype=self.rot.dtype, device=self.rot.device)
        bottom[..., 0, 3] = 1
        top = torch.cat([self.rot, self.trans[..., None]], -1)
        return torch.cat([top, bottom], -2)

    @staticmethod
    def from_tensor(m):
        return Rigid(m[..., :3, :3], m[..., :3, 3])

    @staticmethod
    def cat(rigids, dim):
        d = dim if dim >= 0 else dim - 1
        return Rigid(torch.cat([r.rot for r in rigids], d - 1 if dim < 0 else d),
                     torch.cat([r.trans for r in rigids], d))

    @staticmethod
    def stack(rigids, dim):
        d = dim if dim >= 0 else dim - 1
        return Rigid(torch.stack([r.rot for r in rigids], d - 1 if dim < 0 else d),
                     torch.stack([r.trans for r in rigids], d))


def frame_from_3_points(x1, x2, x3, eps=1e-8):
    """Supplementary Alg. 21: origin x2, x-axis towards x3, x1 in the xy-plane (y > 0)."""
    v1 = x3 - x2
    v2 = x1 - x2
    e1 = v1 / torch.sqrt((v1 ** 2).sum(-1, keepdim=True) + eps)
    u2 = v2 - e1 * (e1 * v2).sum(-1, keepdim=True)
    e2 = u2 / torch.sqrt((u2 ** 2).sum(-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    return Rigid(torch.stack([e1, e2, e3], -1), x2)


def frame_from_axis(origin, axis_from, ref, eps=1e-8):
    """Frame with origin `origin`, x-axis along axis_from->origin, `ref` in xy-plane (y > 0)."""
    v1 = origin - axis_from
    v2 = ref - origin
    e1 = v1 / torch.sqrt((v1 ** 2).sum(-1, keepdim=True) + eps)
    u2 = v2 - e1 * (e1 * v2).sum(-1, keepdim=True)
    e2 = u2 / torch.sqrt((u2 ** 2).sum(-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    return Rigid(torch.stack([e1, e2, e3], -1), origin)


def quat_to_rot(q):
    """q: [..., 4] (w, x, y, z), normalised inside."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def rot_x(sin, cos):
    """Rotation about the x-axis by the angle given as (sin, cos)."""
    one, zero = torch.ones_like(sin), torch.zeros_like(sin)
    return torch.stack([one, zero, zero,
                        zero, cos, -sin,
                        zero, sin, cos], -1).reshape(*sin.shape, 3, 3)


def random_rotation(*shape, generator=None):
    q = torch.randn(*shape, 4, generator=generator)
    return quat_to_rot(q)

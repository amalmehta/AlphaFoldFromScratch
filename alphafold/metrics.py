"""Structure-quality metrics: lDDT-Ca, C-alpha RMSD after superposition, TM-score, pLDDT."""
import torch

from alphafold.loss import lddt_ca


def kabsch_rmsd(pred, true, mask):
    """pred/true [N,3], mask [N]. RMSD after optimal superposition."""
    m = mask.bool()
    p, t = pred[m].double(), true[m].double()
    p, t = p - p.mean(0), t - t.mean(0)
    u, _, vt = torch.linalg.svd(p.T @ t)
    d = torch.sign(torch.det(u @ vt))
    rot = u @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ vt
    return torch.sqrt(((p @ rot - t) ** 2).sum(-1).mean()).item()


def tm_score(pred, true, mask, n_iter=20):
    """Approximate TM-score: superpose on residues within progressively tighter cut-offs."""
    m = mask.bool()
    p, t = pred[m].double(), true[m].double()
    L = len(p)
    d0 = max(0.5, 1.24 * max(L - 15, 1) ** (1 / 3) - 1.8)
    best, w = 0.0, torch.ones(L, dtype=torch.float64, device=p.device)
    for _ in range(n_iter):
        pc = (p * w[:, None]).sum(0) / w.sum()
        tc = (t * w[:, None]).sum(0) / w.sum()
        u, _, vt = torch.linalg.svd(((p - pc) * w[:, None]).T @ (t - tc))
        d = torch.sign(torch.det(u @ vt))
        rot = u @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ vt
        dist = (((p - pc) @ rot - (t - tc)) ** 2).sum(-1).sqrt()
        best = max(best, (1 / (1 + (dist / d0) ** 2)).sum().item() / L)
        w_new = (dist < max(d0, 1.0) * 2).double()
        if w_new.sum() < 3:
            break
        w = w_new
    return best


def plddt_from_logits(logits):
    n = logits.shape[-1]
    centers = (torch.arange(n, device=logits.device, dtype=logits.dtype) + 0.5) / n
    return (torch.softmax(logits, -1) * centers).sum(-1) * 100


def evaluate_structure(out, b):
    pred = out["atom14"][0, :, 1]
    true = b["atom14_gt_positions"][0, :, 1]
    mask = b["atom14_gt_exists"][0, :, 1]
    return {
        "lddt_ca": (lddt_ca(pred[None], true[None], mask[None])[0] * mask).sum().item() / mask.sum().item(),
        "rmsd_ca": kabsch_rmsd(pred, true, mask),
        "tm_score": tm_score(pred, true, mask),
        "plddt": plddt_from_logits(out["plddt_logits"][0]).mean().item(),
    }

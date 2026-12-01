import torch
import torch.nn.functional as F


def supcon_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    N = z.shape[0]
    device = z.device

    sim = torch.matmul(z, z.T) / temperature

    labels = labels.reshape(-1, 1)
    pos_mask = (labels == labels.T).float()
    pos_mask.fill_diagonal_(0.0)

    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    exp_sim = torch.exp(sim)

    denom = (exp_sim * (1.0 - torch.eye(N, device=device))).sum(dim=1, keepdim=True)

    num_pos = pos_mask.sum(dim=1)
    valid_mask = num_pos > 0

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    log_prob = torch.log(exp_sim / denom + 1e-8)

    pos_log_prob = (pos_mask * log_prob).sum(dim=1)
    loss = -(pos_log_prob[valid_mask] / num_pos[valid_mask]).mean()

    return loss

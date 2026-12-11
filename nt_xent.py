import torch
import torch.nn.functional as F


def nt_xent(z1, z2, temperature=0.5):
    """NT-Xent loss (SimCLR, Chen et al. 2020, Eq. 1).

    z1, z2: [N, d] projections of the two views of the same N images
            (row i of z1 and row i of z2 come from the same image = positive pair).
    Every view is compared with all 2N-1 other views; its partner is the "correct class".
    """
    N = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)                 # [2N, d]  all views together
    z = F.normalize(z, dim=1)                      # length 1 -> dot product = cosine similarity
    sim = z @ z.T / temperature                    # [2N, 2N] similarity of every pair, divided by tau

    # a view must not be compared with itself -> remove the diagonal
    self_mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))   # exp(-inf) = 0

    # the partner of view i is i+N (first half) or i-N (second half)
    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)

    # -log( exp(sim with partner) / sum of exp(sim with all others) ), averaged over 2N views
    return F.cross_entropy(sim, targets)

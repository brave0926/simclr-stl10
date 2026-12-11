import math
import torch
import torch.nn.functional as F
from nt_xent import nt_xent


def nt_xent_slow(z1, z2, temperature=0.5):
    """Same loss written as a plain loop, straight from the paper's equation."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n2 = z.shape[0]
    N = n2 // 2
    total = 0.0
    for i in range(n2):
        j = i + N if i < N else i - N                                   # partner of i
        top = math.exp((z[i] @ z[j]).item() / temperature)
        bottom = sum(math.exp((z[i] @ z[k]).item() / temperature) for k in range(n2) if k != i)
        total += -math.log(top / bottom)
    return total / n2


torch.manual_seed(0)
N, d = 8, 128

z1, z2 = torch.randn(N, d), torch.randn(N, d)
fast, slow = nt_xent(z1, z2).item(), nt_xent_slow(z1, z2)
print(f"1) fast {fast:.6f}  vs  loop {slow:.6f}  -> equal: {abs(fast - slow) < 1e-4}")
print(f"2) random views: loss {fast:.3f}  (log(2N-1) = {math.log(2 * N - 1):.3f})")
print(f"3) identical views: loss {nt_xent(z1, z1.clone()).item():.3f}  (should be much lower)")
z1.requires_grad_(True)
nt_xent(z1, z2).backward()
print(f"4) gradient exists: {z1.grad is not None and z1.grad.abs().sum().item() > 0}")

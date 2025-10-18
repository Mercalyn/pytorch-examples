import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

i = torch.rand([3, 3, 3], dtype=torch.float64, device=devc)
i.mul_(16)
print(f"{i}")

j = torch.tensor([1, 0, 1], dtype=torch.float64, device=devc)
j = torch.reshape(j, [-1, 1, 1])
print(f"{j}")

"""
k = torch.where(j == 1, i, 0)
print(f"{k}")
"""

i.mul_(j)
print(f"{i}")

l = torch.quantile(i, .5)
print(f"{l}")

m = torch.sum(i, dim=2)
print(f"{m}")
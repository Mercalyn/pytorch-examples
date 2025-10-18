import torch

torch.device(0)
torch.set_default_dtype(torch.float64)
x = torch.rand(5, 3)
print(x)

y = x.add(1)
print(y)

x.add_(1) # add to directly
print(x)
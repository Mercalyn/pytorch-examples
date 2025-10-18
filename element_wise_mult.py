import torch

torch.device(0)
torch.set_default_dtype(torch.float64)
x = torch.rand([5, 3])
y = torch.rand([5, 3])
print(x)
print(y)

x.mul_(y)
print(x)

# can also do z = torch.mul(x, y)
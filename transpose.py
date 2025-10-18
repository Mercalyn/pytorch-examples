import torch

torch.device(0)
torch.set_default_dtype(torch.float64)

x = torch.rand(5, 3)
print(x)
print(x.T) # 2d reversed
print()

y = torch.rand([2,3,4])
print(y)
print(y.mT) # transpose but with any
import torch

torch.device(0)
torch.set_default_dtype(torch.float64)

x = torch.rand(5, 3)
print(x)
print(x[0][0].item()) # item() to get raw number back out of tensor
print()

y = torch.ones_like(x, dtype=torch.int16)
print(y)

z = torch.zeros([3, 4], dtype=torch.int16)
print(z)

print(z.is_cuda) # if stored on gpu
print(z.device) # where tensor stored?
print()

print(z.size()) # torch.Size([3, 4])
print(z.shape) # same as .size() but attr
print(z.size(dim=0)) # 3
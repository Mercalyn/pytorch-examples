import torch

#torch.device(0) # can also use this
devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

x = torch.rand([5, 3])
print(x.device)

x = x.to(devc)
print(x.device)

y = x.cuda()
print(y.device)

print('Memory Usage:')
print('Allocated:', round(torch.cuda.memory_allocated(0)/1024**2,1), 'MB')
print('Cached:   ', round(torch.cuda.memory_reserved(0)/1024**2,1), 'MB')
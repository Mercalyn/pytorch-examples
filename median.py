import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

"""
exact median
>>> 2
"""
j = torch.tensor(
    [0, 1, 2, 3, 4],
    
    dtype=torch.float64, device=devc)

k = torch.median(j)
print(k)


"""
non exact median
>>> 1.0 instead of 1.5, use quantile instead for this
"""
l = torch.tensor(
    [0, 1, 2, 3],
    
    dtype=torch.float64, device=devc)

m = torch.median(l)
print(m)
import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

"""
exact quantile
>>> 2
"""
j = torch.tensor(
    [0, 1, 2, 3, 4],
    
    dtype=torch.float64, device=devc)

k = torch.quantile(j, q=.5) # also has dim= for reduction dim
#print(k)


"""
nonexact quantile
linear interpolations:

with q=.6 it should just be under the 2 somewhere
linear = 1.8 (default mode)
lower = 1 (floor)
higher = 2 (ceil)
midpoint = 1.5
nearest 2 = (round)
"""
l = torch.tensor(
    [0, 1, 2, 3],
    
    dtype=torch.float64, device=devc)

m = torch.quantile(l, q=.6) # also has dim= for reduction dim
#print(m)


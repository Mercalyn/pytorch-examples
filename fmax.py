import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

"""
element-wise max
equivalent to torch.maximum() but non-NaN elements are considered higher val
"""

i = torch.tensor(
    [[[1,2,3],
    [4,5,6]],
    
    [[-11,-12,-13],
    [14,15,16]]],
    
    dtype=torch.float64, device=devc)

j = torch.tensor(
    [[[3,2,1],
    [4,5,6]],
    
    [[0,1,2],
    [-4,-5,-6]]],
    
    dtype=torch.float64, device=devc)

k = torch.fmax(i, j)
print(k)
"""

"""
import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

x = torch.tensor([[1,2,3],
                  [4,5,6]], dtype=torch.float64, device=devc)

y = torch.tensor([[[7,8],
                  [9,10],
                  [11,12]],
                  
                  [[17,18],
                   [19,20],
                   [21,22]]], dtype=torch.float64, device=devc)
z = torch.matmul(x, y)
print(z)
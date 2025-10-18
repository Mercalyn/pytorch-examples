import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

x = torch.tensor([[1,2,3],
                  [4,5,6]], dtype=torch.float64, device=devc)

y = torch.where(2 < x < 4, x, 0) # can't do this
print(y)
import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

x = torch.tensor(
    [[0,0,3,0,0],
    [4,5,0,0,0]], 
    dtype=torch.float64, device=devc
)

y = torch.nonzero(x)
print(f"{y}")

z = x[0, 2]
print(f"{z}")


qt = torch.quantile(x, .5, dim=1, keepdim=True)
print(f"{qt}")

import torch

#torch.device(0) # can also use this
devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

x = torch.rand([5, 3], device=devc) # can also set device=0, or device="cuda:0"
print(x)

print(x.is_cuda) # if stored on gpu
print(x.device) # where tensor stored? # "cpu" or "cuda:0"
print(x.get_device()) # -1 for cpu, 0+ gpu number
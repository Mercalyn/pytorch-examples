import torch

print(torch.cuda.is_available()) # True
print(torch.cuda.device_count()) # 1
print(torch.cuda.current_device()) # 0 means index 0 GPU device

torch.device(0)
print(torch.cuda.get_device_name())
print('Memory Usage:')
print('Allocated:', round(torch.cuda.memory_allocated(0)/1024**2,1), 'MB')
print('Cached:   ', round(torch.cuda.memory_reserved(0)/1024**2,1), 'MB')



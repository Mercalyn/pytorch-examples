import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

"""
for conv, I will do:
no strides: skipping inputs destroys granularity with each timestep, reduction in data is what pooling does, but keeps the resolution per step
no padding: a reduction in input data is desired(especially in OHLCV direction) 
no dilation: skipping input data again destroys granularity

for pool:
no padding
strides: whole point 
no dilation: choice, just diff organization than striding
"""

# find highest in flattened, no dim named
i = torch.tensor(
    [[[1,2,3],
      [4,5,6]],
     
     [[4,8,9],
      [0,0,0]],
    
    [[-11,-12,-13],
     [ 14, 15, 16]]],
    
    dtype=torch.float64, device=devc)

mpool = torch.nn.MaxPool1d(3)

k = mpool(i)
print(k)
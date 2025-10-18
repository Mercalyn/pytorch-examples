"""
https://saturncloud.io/blog/pytorch-tensor-indexing-a-comprehensive-guide/
also lists logic(bool) selection
"""
import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

i = torch.zeros([12, 10], dtype=torch.float64, device=devc)
print(i)

# set with selection
i[1, 2:4] = 44 # inclusive:exclusive, has 2. essentially 1 implicitly means 1:2, as would 7 to 7:8 automatically
i[1, 4:7] = 33 # butted up to previous 44 has 3
i[2, 7:13] = 11 # does not roll to beginning, :10 was last
i[8:10, 5] = 22 # multi line
print(i)

"""
how to set a specific selection within 3d tensor
-
used by the piano roll system
-
https://saturncloud.io/blog/pytorch-tensor-indexing-a-comprehensive-guide/
also lists logic(bool) selection
"""
import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)

i = torch.zeros([3, 12, 10], dtype=torch.float64, device=devc)
j = torch.ones([12, 10], dtype=torch.float64, device=devc)

# set with selection
i[2, 1, 2:4] = 44 # inclusive:exclusive, has 2. essentially 1 implicitly means 1:2, as would 7 to 7:8 automatically
i[2, 1, 4:7] = 33 # butted up to previous 44 has 3
i[2, 2, 6:9] = torch.tensor([3,4,5]) # can inject a tensor
i[2, 4:6, 6:9] = torch.tensor([[3,4,5],[6,7,8]]) # the sizes must match in at least one dim, but can broadcast ex. [[3],[6]] or [3,4,5]
i[0:3, 8:10, 5] = 22 # multi line

i[0] = j # can simply assign a depth to a 2d array, same as i[0, :, :]
print(i)

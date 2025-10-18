"""
test to see if you can set a slice of something in both 2d and 3d tensors
by only using a 1d indexer
"""

import torch
i = torch.rand([4, 3, 3])
j = torch.rand([4, 3])

print(i)
#print(j)

i[:] = 0
print(i)
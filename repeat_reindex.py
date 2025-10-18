"""
test to see if you can reindex and duplicate
yes, you can
"""

import torch
i = torch.tensor(
    [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9]]
)

print(i)

k = torch.tensor([2, 0, 2])
j = i[k]

print(j)
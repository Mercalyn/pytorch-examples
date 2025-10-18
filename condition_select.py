import torch

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)
torch.set_printoptions(sci_mode=False)

"""
i = torch.tensor(
    [[1,2,3],
    [4,5,6],
    [11,12,13],
    [14,15,16]],
    
    dtype=torch.float64, device=devc)

"""

scores = torch.rand([10])
qt = torch.quantile(scores, .8, interpolation="nearest") # find score of x quantile
selection = torch.where(scores >= qt, 1, 0) # set 1 if included, 0 otherwise
print(scores)
print(qt)
print(selection)

members3d = torch.rand([10, 3, 3])
print(members3d)

passingIndices = selection.nonzero() # slice out 0s
print(passingIndices)

onlyIncluded = members3d[passingIndices] # only include those who passed
print(onlyIncluded)

"""
j = scores.nonzero() # slices out zeros, returns indices
print(j)

origin = torch.ones([24, 2, 2])

k = origin[j] # include only j indices
print(k)
"""
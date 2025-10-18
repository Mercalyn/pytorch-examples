"""
shortcuts
"""

import torch
import math
import os
os.system("cls")

devc = torch.device(type="cuda")

a = torch.tensor([
    [3, 8, 2, 3], # 0
    [7, 0, 4, 5], # 1
    [4, 8, 2, 5], # 2
    [2, 6, 1, 6], # 3
    [8, 8, 2, 5] # last one needed to trip exits, does not run thru track()
], device=devc, dtype=torch.float32)

print(f"{a}")

# + element-wise
b = a + 1
print(f"{b}")

# in place decrement
# note that using this increment/decrement shorthand will break pytorch's autograd
b -= 2
print(f"{b}")

# mat mul
c = torch.tensor([0,1,1,0,0], device=devc, dtype=torch.float32)
d = c @ a
print(f"{d}")

# pow
e = a**2
print(f"{e}")

# sqrt
f = e.sqrt()
print(f"{f}")

# * element-wise
g = a * 2
print(f"{g}")

# / el
h = g / 10
print(f"{h}")

# direct sum
i = a.sum(dim=0)
print(f"{i}")

# easy negate
j = -a
print(f"{j}")

# bool mask
print(f"{a}")
l = torch.tensor([0,1,1,0,0], device=devc, dtype=torch.bool)
# m = a[l] # this line with bool: only allow the ones to pass: reduced size

# next 2 lines: m has same size and replaces the true filter "a != 8" set to whatever is set on right hand side
# so this is torch.where(a != 8, 0, a), or can read as set m to a by default, but to 0 where a != 8
m = a.clone()
m[a != 8] = 0
print(f"{m}")

# try shorterhand .. this does not work
# n = a[a != 8] = 0
# print(f"{n}")

o = torch.tensor([0,1,1,0,0], device=devc, dtype=torch.int)
p = a[o] # line 67 but with int: do index of, same size
print(f"{p}")

# unsqueeze / create dimensionality
q = a[:, None] # split 0th dim make that depthier: [y, x] to [z=y, y=1, x=x] or [x] to [y=x, x=1]
print(f"{q}")

r = a[None, :] # put entire thing inside another [y, x] to [z=1, y, x]
print(f"{r}")

# does not work
# s = 2 if a > 2 else 9
# print(f"{s}")

# squeeze?
# s = q.clone()
# s[None, :] = q
# print(f"{s}")
# does nothing actually just use reshape or view tbh
import torch
import os

# setup
torch.set_printoptions(sci_mode=False)
os.system("cls")
gconf = {
    "dtype": torch.float32, # bfloat16 float32 float64 int<x> uint<x>
    "device": torch.device(type="cuda")
}

# init
# a = torch.zeros([2, 4, 3], **gconf)
a = torch.tensor([[1,2,3],[4,5,6],[7,8,9]], **gconf)
b = torch.rand([3, 3], **gconf) # 0-1 # also randn, randint
# a = torch.arange(start=2, end=6, step=1, **gconf)

print(f"\npost init a:\n{a}")
# print(f"\npost init b:\n{b}")

# elem add
# a += 1
# a += b
# print(f"{a}")

# reduction sum along dim/all
a = torch.sum(a)
print(f"{a}")

# elem mult & broadcast
# a *= 2
# print(f"{a}")

# reshape
# a = torch.reshape(a, [-1])
# print(f"{a}")

# selection assignment
# a[:, 0] = -7
# print(f"\npost assignment:\n{a}")

# like mask

# where logic
# a = torch.where(b < .5, 0, a)
# a[b < .5] = 0 # shorthand
# print(f"{a}")

# filter out

# roll

# quantile
# a = torch.quantile(a, q=.6, interpolation="linear")
# print(f"{a}")
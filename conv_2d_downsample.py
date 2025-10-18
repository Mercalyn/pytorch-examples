import torch
"""
mainly to see if all layers in previous are multiplied or just current
yeah, so it depends on how the kernels are setup, but generally speaking every single channel is multiplied by a kernel channel to produce 1 single layer
so a 128 -> 128 isn't just 1:1, it's 16384 layer mults
"""

devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)
print("\n\n\n\n")
torch.set_grad_enabled(False) # turn off gradient function since I don't use it



# filter
kernel0 = torch.randn([3, 1, 2, 2], dtype=torch.float64) # [filters, y, x]
kernel1 = torch.randn([2, 3, 3, 3], dtype=torch.float64)

image = torch.randn([1, 4, 4], dtype=torch.float64)
image = image.reshape(1, 1, 4, 4) # [batches, channels, y, x] keep channels to 1

"""
in_channels = number channels in image, e.g: 3 for RGB
out_channels = channels produced by conv = num filters produced
kernel_size= single filter's 2d shape, so (2, 2) here
stride can also be a 2d shape [2, 1]

padding of 1 will create a border 1 thick around whole image
but what to fill that padding with? "zeros" for 0, "reflect", "replicate", "circular
I dont like padding really, just have maximum size filter, and let the contractor fill w/ zeros to nullify

interesting note when kernel has multiple filters ex. [5, 1, 2, 2] and image has multiple batches ex. [6, 1, 4, 4], output will separate multiply into [6, 5, 3, 3]
"""
conv0 = torch.nn.Conv2d(in_channels=1, out_channels=3, kernel_size=(2, 2), stride=1, bias=False, padding=0, padding_mode="replicate", device=devc)
conv0.weight = torch.nn.Parameter(kernel0)
output = conv0(image)

print(f"image:\n{image}\n")
print(f"kernel0:\n{kernel0}\n")
print(f"output:\n{output}\n")
print(output.size())

conv1 = torch.nn.Conv2d(in_channels=3, out_channels=2, kernel_size=(3, 3), stride=1, bias=False, padding=0, padding_mode="replicate", device=devc)
conv1.weight = torch.nn.Parameter(kernel1)
output = conv1(output)

print(f"kernel1:\n{kernel1}\n")
print(f"output:\n{output}\n")

"""
output size [batch, tools/filters, y, x]
"""
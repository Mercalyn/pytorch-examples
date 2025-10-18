import torch

"""
OLD:
better notes in conv_2d_multi_filters















I think using 2d with just a flat 1 for batch numbers is probably best,
1d doesn't have enough image dimensions and might not work how I want it to
..
or you _could_ use conv1d with length being minute timestep, and the height combining type of contract(spot/future price) with OHLCV.
still think conv2d is better
..
also think that training cards before the convolution is a bad idea, should let all the tooling convolve all the inputs, then slice them up before pooling
"""
devc = torch.device(type="cuda")
torch.set_default_dtype(torch.float64)
print("\n\n\n\n")



# filter
kernel = torch.tensor( 
    [[0, -1, 0], 
    [-1, 5, -1],  
    [0, -1, 0]], dtype=torch.float64)

kernel = kernel.reshape(1, 1, 3, 3)

# bias
bias = torch.tensor([5.])

image = torch.tensor( 
    [[0, 4, 0, 0], 
    [2, 7, 4, -3],  
    [0, -3, 0, 9],
    [0, 0, 20, 0]], dtype=torch.float64)
image = image.reshape(1, 1, 4, 4)

"""
in_channels = number layers in image, e.g: 3 for RGB
kernel/filter depth must match image depth
batch = number of images = what I call training cards
..... can I actually call a 4d training kernel???

dim:
[batch, num channels per image, height image, width image]
aka
[training card, price type(spot/contract)(size must match), ohlc, minute]

out_channels = number of filters = the different toolsets that are available to contractors

final result dim
[batch, num channels per image, height(padding and stride modded), width(padding and stride modded)]

so really,
conv = torch.nn.Conv2d(in_channels=num diff price types, out_channels=num toolsets, kernel_size=3, stride=1, bias=True)
kernel size is either 1 int for similar length 2d filter, or something like [3, 3]
stride can also be a 2d shape [2, 1]

padding of 1 will create a border 1 thick around whole image
but what to fill that padding with? "zeros" for 0, "reflect", "replicate", "circular
I dont like padding really, just have maximum size filter, and let the contractor fill w/ zeros to nullify
"""
conv = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=[3, 3], stride=1, bias=False, padding=0, padding_mode="replicate", device=devc)

conv.weight = torch.nn.Parameter(kernel)
conv.bias = torch.nn.Parameter(bias)

output = conv(image)

print(image)
print()
print(output)

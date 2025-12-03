import torch

# 1. Create a random tensor
x = torch.rand(5, 3)

# 2. Move it to the GPU (this will crash if the connection is bad)
x = x.to('cuda')

# 3. Perform a matrix multiplication on the GPU
y = torch.matmul(x, x.t())

print("Success! Calculation performed on:")
print(y.device) # Should print type='cuda:0'
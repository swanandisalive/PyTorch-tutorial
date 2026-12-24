import torch

### AUTOGRAD EXAMPLES ###

# Example 1. y = x
"""x = torch.tensor(3.0, requires_grad=True)
y = x**2

print(x, "\n", y)
y.backward()
print(x.grad)
"""
# Example 2. y = x**2, z = sin(y)
x = torch.tensor(3.0, requires_grad=True)
y = x**2
z = torch.sin(y)
print(x)
print(y)
print(z)
z.backward()
print(x.grad)
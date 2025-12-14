import torch

a = torch.randn(2, 2)
print(a.max())
print(a.max(dim=-1))

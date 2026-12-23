import numpy as np
import torch
import torch.nn as nn
mse=nn.MSELoss()
a=[
    [1,4],
    [2,5],
    [3,6]
]

b=[
    [1,1],
    [1,1],
    [1,1]
]
a=np.array(a)
b=np.array(b)
a=torch.tensor(a,dtype=torch.float)
b=torch.tensor(b,dtype=torch.float)
c=mse(a,b)
print(c)

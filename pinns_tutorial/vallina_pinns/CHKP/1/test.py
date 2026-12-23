import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import torch
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.init()  
a=np.zeros((5,1))
a=a+1
print(a)
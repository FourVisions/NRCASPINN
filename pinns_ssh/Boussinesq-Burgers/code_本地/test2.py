import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pyDOE import lhs
import sys

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

data_u=scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/Boussinesq-Burgers/data/data_u.mat')
data_v=scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/Boussinesq-Burgers/data/data_v.mat')

u=data_u['u']
v=data_v['v']

print(u.shape)
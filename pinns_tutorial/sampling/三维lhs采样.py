import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs

samples=lhs(3,2000)
print(samples.shape)
samples_x=samples[:,0:1]*8-4
samples_y=samples[:,1:2]*8-4
samples_t=samples[:,2:3]*2-1

print(samples_x.shape)
print(samples_y.shape)
print(samples_t.shape)
samples=np.hstack((samples_x,samples_y,samples_t))
print(samples.shape)
print(samples)
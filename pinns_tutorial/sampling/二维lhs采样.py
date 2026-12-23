import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs

samples=lhs(2,2000)
print(samples.shape)
samples_x=samples[:,0:1]*2-1
samples_t=samples[:,1:2]
print(samples_x.shape)
print(samples_t.shape)
samples=np.hstack((samples_x,samples_t))
print(samples.shape)

#
# plt.scatter(samples[:,0],samples[:,1],c='blue',marker='o')
# plt.grid()
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.ndimage import gaussian_filter1d


data_q = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new2/second_q.mat')
data_v = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new2/second_v.mat')

q = data_q['q2']
q_real = np.real(q)
q_imag = np.imag(q)
q_module = np.sqrt(q_real ** 2 + q_imag ** 2)
v = data_v['v2']

t = data_v['tt']
x = data_v['xx']
x=np.flip(x)
x=x.flatten()

q_module=np.flip(q_module[:,400:401])
q_module=q_module.reshape(1,-1)
q_module=q_module.flatten()
# q_module=gaussian_filter1d(q_module, sigma=5)

q_nrc=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/q_nrc_t0.npy")
# q_nrc = gaussian_filter1d(q_nrc, sigma=5)

q_aspinn=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/q_aspinn_t0.npy")
q_aspinn = gaussian_filter1d(q_aspinn, sigma=5)


q_pinn=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/q_pinn_t0.npy")
# q_pinn = gaussian_filter1d(q_pinn, sigma=5)


plt.figure(figsize=(5, 2.7), layout='constrained')
plt.plot(x, q_module,linewidth=2,label="Exact")  
plt.plot(x,q_nrc,linestyle="--",linewidth=2,label="NRC-ASPINN")
plt.plot(x,q_aspinn,linestyle="--",linewidth=2,label="ASPINN")
plt.plot(x,q_pinn,linestyle="--",linewidth=2,label="PINN")
# plt.xlabel('x')
# plt.ylabel('|q|')
# plt.title("t=0")
# plt.legend(fontsize=5,loc="upper right")
ax=plt.gca()
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
plt.show()


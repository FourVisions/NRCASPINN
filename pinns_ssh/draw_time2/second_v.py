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

v=np.flip(v[:,450:451])
v=v.reshape(1,-1)
v=v.flatten()
# v=gaussian_filter1d(v, sigma=5)

v_nrc=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_nrc_t0.5.npy")
# v_nrc_t0 = gaussian_filter1d(v_nrc_t0, sigma=5)

v_aspinn=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_aspinn_t0.5.npy")
v_aspinn = gaussian_filter1d(v_aspinn, sigma=5)


v_pinn=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_pinn_t0.5.npy")
# v_pinn = gaussian_filter1d(v_pinn, sigma=5)


plt.figure(figsize=(5, 2.7), layout='constrained')
plt.plot(x, v,linewidth=2,label="Exact")  
plt.plot(x,v_nrc,linestyle="--",linewidth=2,label="NRC-ASPINN")
plt.plot(x,v_aspinn,linestyle="--",linewidth=2,label="ASPINN")
plt.plot(x,v_pinn,linestyle="--",linewidth=2,label="PINN")
# plt.xlabel('x')
# plt.ylabel('v')
# plt.title("t=0.5")
# plt.legend(fontsize=5,loc="lower right")
ax=plt.gca()
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
plt.show()


import numpy as np
import matplotlib.pyplot as plt
import scipy.io

plt.rcParams.update({
    "text.usetex": True,  # 如果你电脑安装了 LaTeX，可以设为 True 获得完美效果
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 14,
    "font.size": 12,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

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
####################################################
#命名是05实际是-1
v_n05=np.flip(v[:,300:301])#t=-1
v_n05=v_n05.reshape(1,-1)
v_n05=v_n05.flatten()
v_nrc_n05=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_nrc_tn1.npy")
v_pinn_n05=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_pinn_tn1.npy")

####################################################
v_05=np.flip(v[:,500:501])#t=1
v_05=v_05.reshape(1,-1)
v_05=v_05.flatten()
v_nrc_05=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_nrc_t1.npy")
v_pinn_05=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_pinn_t1.npy")
####################################################
v_01=np.flip(v[:,410:411])#t=0.1
v_01=v_01.reshape(1,-1)
v_01=v_01.flatten()
v_nrc_01=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_nrc_t01.npy")
v_pinn_01=np.load("W:/documents/dev/python/pinns_ssh/draw_time2/data/v_pinn_t01.npy")
#drawing
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
lines = [] # 用于收集图例句柄


ax0=axes[0]
l11, = ax0.plot(x, v_n05, color='black', linewidth=3, label='True $v(x,t)$')
l12, = ax0.plot(x, v_nrc_n05, color='c', linestyle='--', linewidth=3, label='NRCASPINN')
l13, = ax0.plot(x, v_pinn_n05, color='red', linestyle='--', linewidth=3, label='PINNs')
lines=[l11,l12,l13]
# 设置每个子图的标题
ax0.set_title(f'$t = -1$', pad=10)
    # 设置坐标轴范围
ax0.set_xlim([-3, 3])
ax0.set_ylim([-2.3, 2.3])
    # 设置刻度
ax0.set_xticks([-3,-1.5, 0, 1.5, 3])
ax0.set_yticks([-2, -1,0,1,2])
ax0.set_xlabel('$x$', fontsize=14)
ax0.set_ylabel('$v(x,t)$', fontsize=16)


ax1=axes[1]
l21, = ax1.plot(x, v_01, color='black', linewidth=3, label='True $v(x,t)$')
l22, = ax1.plot(x, v_nrc_01, color='c', linestyle='--', linewidth=3, label='NRCASPINN')
l23, = ax1.plot(x, v_pinn_01, color='red', linestyle='--', linewidth=3, label='PINNs')
# 设置每个子图的标题
ax1.set_title(f'$t = 0.1$', pad=10)
    # 设置坐标轴范围
ax1.set_xlim([-3, 3])
ax1.set_ylim([-2.3, 2.3])
    # 设置刻度
ax1.set_xticks([-3,-1.5, 0, 1.5, 3])
ax1.set_yticks([-2, -1,0,1,2])
ax1.set_xlabel('$x$', fontsize=14)
ax1.set_ylabel('$v(x,t)$', fontsize=16)

ax2=axes[2]
l31, = ax2.plot(x, v_05, color='black', linewidth=3, label='True $v(x,t)$')
l32, = ax2.plot(x, v_nrc_05, color='c', linestyle='--', linewidth=3, label='NRCASPINN')
l33, = ax2.plot(x, v_pinn_05, color='red', linestyle='--', linewidth=3, label='PINNs')
# 设置每个子图的标题
ax2.set_title(f'$t = 1$', pad=10)
    # 设置坐标轴范围
ax2.set_xlim([-3, 3])
ax2.set_ylim([-2.3, 2.3])
    # 设置刻度
ax2.set_xticks([-3,-1.5, 0, 1.5, 3])
ax2.set_yticks([-2, -1,0,1,2])
ax2.set_xlabel('$x$', fontsize=14)
ax2.set_ylabel('$v(x,t)$', fontsize=16)


plt.subplots_adjust(wspace=0.3, bottom=0.25)
fig.legend(handles=lines, 
        labels=['Exact', 'NRCASPINN','PINNs'],
        loc='lower center', 
        bbox_to_anchor=(0.5, 0.02), 
        ncol=3, 
        frameon=False)


plt.show()
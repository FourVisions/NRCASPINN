import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pyDOE import lhs
import sys

plt.rcParams.update({
    "text.usetex": True,  # 如果你电脑安装了 LaTeX，可以设为 True 获得完美效果
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 18,
    "font.size": 14,
    "legend.fontsize": 20,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

data_q = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new1/first_q.mat')
data_v = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new1/first_v.mat')

q=data_q['q']
q_real=np.real(q)
q_imag=np.imag(q)
q_module=np.sqrt(q_real**2+q_imag**2)
v=data_v['v']

t=data_v['tt']
x=data_v['xx']
T,X=np.meshgrid(t,x)

#初值
t_i=T[:,0:1]
x_i=X[:,0:1]
tx_i=np.hstack((t_i,x_i))
q_real_i=q_real[:,0:1]
q_imag_i=q_imag[:,0:1]
v_i=v[:,0:1]

#边值
t_b_u=T[0:1,:].reshape(-1,1)
x_b_u=X[0:1,:].reshape(-1,1)
tx_b_u=np.hstack((t_b_u,x_b_u))
q_real_b_u=q_real[0:1,:].reshape(-1,1)
q_imag_b_u=q_imag[0:1,:].reshape(-1,1)
v_b_u=v[0:1,:].reshape(-1,1)

t_b_l=T[600:601,:].reshape(-1,1)
x_b_l=X[600:601,:].reshape(-1,1)
tx_b_l=np.hstack((t_b_l,x_b_l))
q_real_b_l=q_real[600:601,:].reshape(-1,1)
q_imag_b_l=q_imag[600:601,:].reshape(-1,1)
v_b_l=v[600:601,:].reshape(-1,1)

tx_b=np.vstack((tx_b_u,tx_b_l))
q_real_b=np.vstack((q_real_b_u,q_real_b_l))
q_imag_b=np.vstack((q_imag_b_u,q_imag_b_l))
v_b=np.vstack((v_b_u,v_b_l))

#边界和初始分别随机抽取
idx_i = np.random.choice(tx_i.shape[0], 20, replace=False)
tx_i = tx_i[idx_i,:]
q_real_i = q_real_i[idx_i,:]
q_imag_i = q_imag_i[idx_i,:]
v_i = v_i[idx_i,:]

idx_b = np.random.choice(tx_b.shape[0], 40, replace=False)
tx_b = tx_b[idx_b,:]
q_real_b = q_real_b[idx_b,:]
q_imag_b = q_imag_b[idx_b,:]
v_b = v_b[idx_b,:]


t_g1 = T[240:260, 170:430].reshape(-1, 1)
x_g1 = X[240:260, 170:430].reshape(-1, 1)
tx_g1 = np.hstack((t_g1, x_g1))
q_real_g1 = q_real[240:260, 170:430].reshape(-1,1)
q_imag_g1 = q_imag[240:260, 170:430].reshape(-1,1)
v_g1 = v[240:260, 170:430].reshape(-1, 1)
t_g2 = T[120:180, 240:350].reshape(-1, 1)
x_g2 = X[120:180, 240:350].reshape(-1, 1)
tx_g2 = np.hstack((t_g2, x_g2))
q_real_g2 = q_real[120:180, 240:350].reshape(-1,1)
q_imag_g2 = q_imag[120:180, 240:350].reshape(-1,1)
v_g2 = v[120:180, 240:350].reshape(-1, 1)
t_g3 = T[320:380, 240:350].reshape(-1, 1)
x_g3 = X[320:380, 240:350].reshape(-1, 1)
tx_g3 = np.hstack((t_g3, x_g3))
q_real_g3 = q_real[320:380, 240:350].reshape(-1,1)
q_imag_g3 = q_imag[320:380, 240:350].reshape(-1,1)
v_g3 = v[320:380, 240:350].reshape(-1, 1)
idx_g1 = np.random.choice(tx_g1.shape[0], 20,replace=False)
tx_g1 = tx_g1[idx_g1, :]
q_real_g1 = q_real_g1[idx_g1, :]
q_imag_g1 = q_imag_g1[idx_g1, :]
v_g1 = v_g1[idx_g1, :]
idx_g2 = np.random.choice(tx_g2.shape[0], 5,replace=False)
tx_g2 = tx_g2[idx_g2, :]
q_real_g2 = q_real_g2[idx_g2, :]
q_imag_g2 = q_imag_g2[idx_g2, :]
v_g2 = v_g2[idx_g2, :]
idx_g3 = np.random.choice(tx_g3.shape[0], 5,replace=False)
tx_g3 = tx_g3[idx_g3, :]
q_real_g3 = q_real_g3[idx_g3, :]
q_imag_g3 = q_imag_g3[idx_g3, :]
v_g3 = v_g3[idx_g3, :]
tx_gq = np.vstack((tx_g1, tx_g2, tx_g3))
q_real_gq = np.vstack((q_real_g1, q_real_g2,q_real_g3))
q_imag_gq = np.vstack((q_imag_g1, q_imag_g2,q_imag_g3))
v_gq = np.vstack((v_g1, v_g2, v_g3))
#################v####################
t_g4 = T[190:230, 170:260].reshape(-1, 1)
x_g4 = X[190:230, 170:260].reshape(-1, 1)
tx_g4 = np.hstack((t_g4, x_g4))
q_real_g4 = q_real[190:230, 170:260].reshape(-1,1)
q_imag_g4 = q_imag[190:230, 170:260].reshape(-1,1)
v_g4 = v[190:230, 170:260].reshape(-1, 1)
t_g5 = T[190:230, 340:430].reshape(-1, 1)
x_g5 = X[190:230, 340:430].reshape(-1, 1)
tx_g5 = np.hstack((t_g5, x_g5))
q_real_g5 = q_real[190:230, 340:430].reshape(-1,1)
q_imag_g5 = q_imag[190:230, 340:430].reshape(-1,1)
v_g5 = v[190:230, 340:430].reshape(-1, 1)
t_g6 = T[270:310, 170:260].reshape(-1, 1)
x_g6 = X[270:310, 170:260].reshape(-1, 1)
tx_g6 = np.hstack((t_g6, x_g6))
q_real_g6 = q_real[270:310, 170:260].reshape(-1,1)
q_imag_g6 = q_imag[270:310, 170:260].reshape(-1,1)
v_g6 = v[270:310, 170:260].reshape(-1, 1)
t_g7 = T[270:310, 340:430].reshape(-1, 1)
x_g7 = X[270:310, 340:430].reshape(-1, 1)
tx_g7 = np.hstack((t_g7, x_g7))
q_real_g7 = q_real[270:310, 340:430].reshape(-1,1)
q_imag_g7 = q_imag[270:310, 340:430].reshape(-1,1)
v_g7 = v[270:310, 340:430].reshape(-1, 1)
idx_g4 = np.random.choice(tx_g4.shape[0], 5,replace=False)
tx_g4 = tx_g4[idx_g4, :]
q_real_g4 = q_real_g4[idx_g4, :]
q_imag_g4 = q_imag_g4[idx_g4, :]
v_g4 = v_g4[idx_g4, :]
idx_g5 = np.random.choice(tx_g5.shape[0], 5,replace=False)
tx_g5 = tx_g5[idx_g5, :]
q_real_g5 = q_real_g5[idx_g5, :]
q_imag_g5 = q_imag_g5[idx_g5, :]
v_g5 = v_g5[idx_g5, :]
idx_g6 = np.random.choice(tx_g6.shape[0], 5,replace=False)
tx_g6 = tx_g6[idx_g6, :]
q_real_g6 = q_real_g6[idx_g6, :]
q_imag_g6 = q_imag_g6[idx_g6, :]
v_g6 = v_g6[idx_g6, :]
idx_g7 = np.random.choice(tx_g7.shape[0], 5,replace=False)
tx_g7 = tx_g7[idx_g7, :]
q_real_g7 = q_real_g7[idx_g7, :]
q_imag_g7 = q_imag_g7[idx_g7, :]
v_g7 = v_g7[idx_g7, :]
tx_gv = np.vstack((tx_g4, tx_g5, tx_g6, tx_g7))
q_real_gv = np.vstack((q_real_g4, q_real_g5,q_real_g6, q_real_g7))
q_imag_gv = np.vstack((q_imag_g4, q_imag_g5,q_imag_g6, q_imag_g7))
v_gv = np.vstack((v_g4, v_g5, v_g6, v_g7))



#导入模型
class ResBlock(nn.Module):
    def __init__(self):
        super(ResBlock, self).__init__()
        self.fc1 = nn.Linear(100, 100)
        self.fc2 = nn.Linear(100, 100)
        self.tanh = nn.Tanh()
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
    def forward(self, x):
        x0 = x
        x1 = self.tanh(self.fc1(x))
        x2 = self.fc2(x1)
        x3 = self.tanh(x2 * x0 + x0)
        return x3
class PINN(nn.Module):
    def __init__(self, ):
        super(PINN, self).__init__()
        self.input = nn.Linear(2, 100)
        self.tanh = nn.Tanh()
        self.output = nn.Linear(100, 3)
        self.block = nn.ModuleList([ResBlock() for _ in range(5)])
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.zeros_(self.input.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self, x):
        x = self.tanh(self.input(x))
        for i in range(5):
            x = self.block[i](x)
        out = self.output(x)
        return out
    
pinn = PINN()
pinn.load_state_dict(torch.load('W:/documents/dev/python/pinns_ssh/draw_time/first_nrc23.pth',map_location="cuda:0", weights_only=True))
pinn.to(device)
pinn.eval()

#预测
tx=np.hstack((T.flatten()[:,None],X.flatten()[:,None]))
tx_tensor=torch.tensor(tx,dtype=torch.float).to(device)
with torch.no_grad():
    output=pinn(tx_tensor)
    q_real_pred=output[:,0:1].cpu().numpy()
    q_imag_pred=output[:,1:2].cpu().numpy()
    v_pred=output[:,2:3].cpu().numpy().reshape(-1,601)
    q_module_pred=np.sqrt(q_real_pred**2+q_imag_pred**2).reshape(-1,601)
#画图
fig, ax11 = plt.subplots(figsize=(6, 5))
a11 = ax11.pcolormesh(T, X, abs(q_module - q_module_pred), shading='auto', cmap='gist_rainbow')
ax11.set_title(r'\textit{Absolute Error}')
ax11.set_ylabel(r'\textit{x}')
ax11.set_xlabel(r'\textit{t}')
ax11.set_xlim([-3,3])
ax11.set_ylim([-3,3])
ax11.set_xticks([-3,-2,-1, 0, 1,2, 3])
ax11.set_yticks([-3,-2,-1, 0, 1,2, 3])
fig.colorbar(a11, ax=ax11)

# plt.show()
plt.savefig('W:/documents/dev/python/pinns_ssh/draw_fig/fig/q1error2.png')

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pyDOE import lhs
import sys

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.init()  # 显式初始化 CUDA 上下文

def random_seeder(np_seed, torch_seed, torch_cuda_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_cuda_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

random_seeder(3407, 3407, 3407)
############################################################################
############################################################################
data = scipy.io.loadmat('1rogue.mat')
t = data['tt'].flatten()[:, None]
x = data['xx'].flatten()[:, None]
Exact = data['p']# (201,256)
Exact_u = np.real(Exact)
Exact_v = np.imag(Exact)
Exact_h = np.sqrt(Exact_u ** 2 + Exact_v ** 2)

X, T = np.meshgrid(x, t)

X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None])) # (51456, 2)
u_star = Exact_u.flatten()[:, None]
v_star = Exact_v.flatten()[:, None]
h_star = Exact_h.flatten()[:, None]

###########################

xt_t_part1 = []  # 初始值t=-2
u_t_part1 = []
v_t_part1 = []
for i in range(51456):
    if X_star[i][1] == -2:
        xt_t_part1.append(X_star[i])
        u_t_part1.append(u_star[i])
        v_t_part1.append(v_star[i])
xt_t_part1 = np.array(xt_t_part1) # (256,2)
u_t_part1 = np.array(u_t_part1)
v_t_part1 = np.array(v_t_part1)
xt_t_part1_tensor = torch.tensor(xt_t_part1, dtype=torch.float).to(device)
u_t_part1_tensor = torch.tensor(u_t_part1, dtype=torch.float).to(device)
v_t_part1_tensor = torch.tensor(v_t_part1, dtype=torch.float).to(device)

xt_c=[]
xt_b=[]
u_b=[]
v_b=[]

xt_x_part1 = []
u_x_part1 = []
v_x_part1 = []
for i in range(51456):
    if (X_star[i][0] == -2 or X_star[i][0] == 2) and (X_star[i][1] <= -1 and X_star[i][1] >= -2):
        xt_x_part1.append(X_star[i])
        u_x_part1.append(u_star[i])
        v_x_part1.append(v_star[i])
xt_x_part1 = np.array(xt_x_part1)
u_x_part1 = np.array(u_x_part1)
v_x_part1 = np.array(v_x_part1)
xt_x_part1_tensor = torch.tensor(xt_x_part1, dtype=torch.float).to(device)
u_x_part1_tensor = torch.tensor(u_x_part1, dtype=torch.float).to(device)
v_x_part1_tensor = torch.tensor(v_x_part1, dtype=torch.float).to(device)
samples=lhs(2,2000)
x_c=samples[:,0:1]*4-2
t_c=samples[:,1:2]-2
xt_c_part1=np.hstack((x_c,t_c))
xt_c_part1_tensor=torch.tensor(xt_c_part1, dtype=torch.float,requires_grad=True).to(device)
xt_c.append(xt_c_part1_tensor)
xt_b.append(xt_x_part1_tensor)
u_b.append(u_x_part1_tensor)
v_b.append(v_x_part1_tensor)

xt_x_part2 = []
u_x_part2 = []
v_x_part2 = []
for i in range(51456):
    if (X_star[i][0] == -2 or X_star[i][0] == 2) and (X_star[i][1] <= 0 and X_star[i][1] >= -1):
        xt_x_part2.append(X_star[i])
        u_x_part2.append(u_star[i])
        v_x_part2.append(v_star[i])
xt_x_part2 = np.array(xt_x_part2)
u_x_part2 = np.array(u_x_part2)
v_x_part2 = np.array(v_x_part2)
xt_x_part2_tensor = torch.tensor(xt_x_part2, dtype=torch.float).to(device)
u_x_part2_tensor = torch.tensor(u_x_part2, dtype=torch.float).to(device)
v_x_part2_tensor = torch.tensor(v_x_part2, dtype=torch.float).to(device)
samples=lhs(2,2000)
x_c=samples[:,0:1]*4-2
t_c=samples[:,1:2]-1
xt_c_part2=np.hstack((x_c,t_c))
xt_c_part2_tensor=torch.tensor(xt_c_part2, dtype=torch.float,requires_grad=True).to(device)
xt_c.append(xt_c_part2_tensor)
xt_b.append(xt_x_part2_tensor)
u_b.append(u_x_part2_tensor)
v_b.append(v_x_part2_tensor)

xt_x_part3 = []
u_x_part3 = []
v_x_part3 = []
for i in range(51456):
    if (X_star[i][0] == -2 or X_star[i][0] == 2) and (X_star[i][1] <= 1 and X_star[i][1] >= 0):
        xt_x_part3.append(X_star[i])
        u_x_part3.append(u_star[i])
        v_x_part3.append(v_star[i])
xt_x_part3 = np.array(xt_x_part3)
u_x_part3 = np.array(u_x_part3)
v_x_part3 = np.array(v_x_part3)
xt_x_part3_tensor = torch.tensor(xt_x_part3, dtype=torch.float).to(device)
u_x_part3_tensor = torch.tensor(u_x_part3, dtype=torch.float).to(device)
v_x_part3_tensor = torch.tensor(v_x_part3, dtype=torch.float).to(device)
samples=lhs(2,2000)
x_c=samples[:,0:1]*4-2
t_c=samples[:,1:2]
xt_c_part3=np.hstack((x_c,t_c))
xt_c_part3_tensor=torch.tensor(xt_c_part3, dtype=torch.float,requires_grad=True).to(device)
xt_c.append(xt_c_part3_tensor)
xt_b.append(xt_x_part3_tensor)
u_b.append(u_x_part3_tensor)
v_b.append(v_x_part3_tensor)

xt_x_part4 = []
u_x_part4 = []
v_x_part4 = []
for i in range(51456):
    if (X_star[i][0] == -2 or X_star[i][0] == 2) and (X_star[i][1] <= 2 and X_star[i][1] >= 1):
        xt_x_part4.append(X_star[i])
        u_x_part4.append(u_star[i])
        v_x_part4.append(v_star[i])
xt_x_part4 = np.array(xt_x_part4)
u_x_part4 = np.array(u_x_part4)
v_x_part4 = np.array(v_x_part4)
xt_x_part4_tensor = torch.tensor(xt_x_part4, dtype=torch.float).to(device)
u_x_part4_tensor = torch.tensor(u_x_part4, dtype=torch.float).to(device)
v_x_part4_tensor = torch.tensor(v_x_part4, dtype=torch.float).to(device)
samples=lhs(2,2000)
x_c=samples[:,0:1]*4-2
t_c=samples[:,1:2]+1
xt_c_part4=np.hstack((x_c,t_c))
xt_c_part4_tensor=torch.tensor(xt_c_part4, dtype=torch.float,requires_grad=True).to(device)
xt_c.append(xt_c_part4_tensor)
xt_b.append(xt_x_part4_tensor)
u_b.append(u_x_part4_tensor)
v_b.append(v_x_part4_tensor)

############################################################################
# 神经网络
############################################################################

class ResBlock(nn.Module):
    def __init__(self,):
        super(ResBlock,self).__init__()
        self.fc=nn.Linear(20,20)
        self.tanh=nn.Tanh()
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    def forward(self,x):
        res=x
        x=self.tanh(self.fc(x))
        return (x*res+res)
class SubdomainPINN(nn.Module):
    def __init__(self,):
        super(SubdomainPINN,self).__init__()
        self.input=nn.Linear(2,20)
        self.tanh=nn.Tanh()
        self.output=nn.Linear(20,2)
        self.block=nn.ModuleList([ResBlock() for _ in range(8)])
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.zeros_(self.input.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self,x):
        x=self.tanh(self.input(x))
        for i in range(8):
            x=self.block[i](x)
        out=self.output(x)
        return out

mse = nn.MSELoss()


def residual_f(collocation_points,Net):
    u=Net(collocation_points)[:,0:1]
    v=Net(collocation_points)[:,1:2]
    # 计算一阶导数
    grad_u = torch.autograd.grad(u, collocation_points,
                                 grad_outputs=torch.ones_like(u),
                                 create_graph=True, retain_graph=True)[0]
    du_dx = grad_u[:, 0:1]
    du_dt = grad_u[:, 1:2]
    # 计算二阶导数
    grad_du_dx = torch.autograd.grad(du_dx, collocation_points,
                                     grad_outputs=torch.ones_like(du_dx),
                                     create_graph=True, retain_graph=True)[0]
    d2u_dx2 = grad_du_dx[:, 0:1]

    grad_v = torch.autograd.grad(v, collocation_points,
                                 grad_outputs=torch.ones_like(v),
                                 create_graph=True, retain_graph=True)[0]
    dv_dx = grad_v[:, 0:1]
    dv_dt = grad_v[:, 1:2]
    # 计算二阶导数
    grad_dv_dx = torch.autograd.grad(dv_dx, collocation_points,
                                     grad_outputs=torch.ones_like(dv_dx),
                                     create_graph=True, retain_graph=True)[0]
    d2v_dx2 = grad_dv_dx[:, 0:1]
    f_u = du_dt + 0.5 * d2v_dx2 + (u ** 2 + v ** 2) * v
    f_v = dv_dt - 0.5 * d2u_dx2 - (u ** 2 + v ** 2) * u
    res_ = mse((f_u + f_v), torch.zeros_like(f_u + f_v))
    return res_
class TDD:
    def __init__(self,t_domains=[[-2,-1],[-1,0],[0,1],[1,2]]):
        self.t_domains=t_domains
        self.subnets=[]
        for _ in range(len(t_domains)):
            net=SubdomainPINN().to(device)
            self.subnets.append(net)

    def train_subdomain(self,sub_idx):
        net=self.subnets[sub_idx]
        t_start,t_end = self.t_domains[sub_idx]
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt_internal=xt_c[sub_idx]
        xt_boundary=xt_b[sub_idx]
        u_boundary=u_b[sub_idx]
        v_boundary=v_b[sub_idx]
        if sub_idx==0:
            xt_initial=xt_t_part1_tensor
            u_initial=u_t_part1_tensor
            v_initial=v_t_part1_tensor
        else:
            x=np.linspace(-2,2,256).reshape(-1,1)
            t=np.zeros_like(x)
            t=(sub_idx-2)+t
            xt_initial=np.hstack((x,t))
            xt_initial=torch.tensor(xt_initial, dtype=torch.float).to(device)
            with torch.no_grad():
                u_initial=self.subnets[sub_idx-1](xt_initial)[:,0:1]
                v_initial=self.subnets[sub_idx-1](xt_initial)[:,1:2]
        for epoch in range(10):
            net.train()
            optimizer.zero_grad()
            u_boundary_out=net(xt_boundary)[:,0:1]
            v_boundary_out=net(xt_boundary)[:,1:2]
            loss_b=mse(u_boundary_out,u_boundary)+mse(v_boundary_out,v_boundary)
            u_initial_out=net(xt_initial)[:,0:1]
            v_initial_out=net(xt_initial)[:,1:2]
            loss_i=mse(u_initial_out,u_initial)+mse(v_initial_out,v_initial)
            loss_f=residual_f(xt_internal,net)
            loss=loss_b+loss_i+loss_f
            loss.backward()
            optimizer.step()
            print(f"Subdomain {sub_idx}, Epoch {epoch+1}, Loss: {loss.item()}")

    def train_all(self,):
        for i in range(len(self.subnets)):
            print(f"Training subdomain {i}...")
            self.train_subdomain(i)

    def predict(self,xt_test):
        uv_pred=np.zeros_like(xt_test)
        xt_test_tensor=torch.tensor(xt_test, dtype=torch.float).to(device)
        for i in range(xt_test.shape[0]):
            if xt_test[i][1]>=-2 and xt_test[i][1]<-1:
                net=self.subnets[0]
            elif xt_test[i][1]>=-1 and xt_test[i][1]<0:
                net=self.subnets[1]
            elif xt_test[i][1]>=0 and xt_test[i][1]<1:
                net=self.subnets[2]
            else:
                net=self.subnets[3]
            with torch.no_grad():
                uv_pred[i]=net(xt_test_tensor).cpu().detach().numpy()[i]
        u_pred=uv_pred[:,0:1]
        v_pred=uv_pred[:,1:2]
        h_pred=np.sqrt(u_pred**2+v_pred**2).reshape(201,256)
        return h_pred

    def plotting(self,):
        h_pred=self.predict(X_star)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=[15, 5])
        a1 = ax1.pcolormesh(X, T, Exact_h, shading='auto', cmap='gist_rainbow')
        fig.colorbar(a1, ax=ax1)
        a2 = ax2.pcolormesh(X, T, h_pred, shading='auto', cmap='gist_rainbow')
        fig.colorbar(a2, ax=ax2)
        a3 = ax3.pcolormesh(X, T, np.abs(Exact_h - h_pred), shading='auto', cmap='gist_rainbow')
        fig.colorbar(a3, ax=ax3)
        plt.show()

if __name__ == "__main__":
    pinn=TDD()
    pinn.train_all()
    pinn.plotting()


















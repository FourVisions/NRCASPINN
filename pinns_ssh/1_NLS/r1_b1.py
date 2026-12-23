import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pyDOE import lhs
import sys

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

data=scipy.io.loadmat('NLSE_RW1_B1_b0.02.mat')

t = data['T'].flatten() #(401,)
x = data['X'].flatten() #(512,)
x=np.flip(x)
Exact = data['q_mat']# (512, 401)
Exact_u = np.real(Exact)
Exact_v = np.imag(Exact)
Exact_h = np.sqrt(Exact_u ** 2 + Exact_v ** 2)

t1=t[0:101]   #(101,)
t2=t[100:176] #(76,)
t3=t[175:226] #(51,)
t4=t[225:301] #(76,)
t5=t[300:401] #(101,)

u1=Exact_u[:,0:101]   #(512, 101)
v1=Exact_v[:,0:101]
u2=Exact_u[:,100:176] #(512, 76)
v2=Exact_v[:,100:176]
u3=Exact_u[:,175:226] #(512, 51)
v3=Exact_v[:,175:226]
u4=Exact_u[:,225:301] #(512, 76)
v4=Exact_v[:,225:301]
u5=Exact_u[:,300:401] #(512, 101)
v5=Exact_v[:,300:401]
"""第一部分"""
T1,X1=np.meshgrid(t1,x)#(512, 101)
t1i=T1[:,0:1]
x1i=X1[:,0:1]
print(x1i)

sys.exit()


T, X = np.meshgrid(t, x) # (512, 401)

X_star = np.hstack((T.flatten()[:, None], X.flatten()[:, None])) # (205312,2)
u_star = Exact_u.flatten()[:, None] #(205312,1)
v_star = Exact_v.flatten()[:, None] #(205312,1)
h_star = Exact_h.flatten()[:, None] #(205312,1)
"""以下构造训练集"""
"""第一部分"""
xt_t_n4 = []  # 初始值t=-4
u_t_n4 = []
v_t_n4 = []
for i in range(205312):
    if X_star[i][0] == -4:
        xt_t_n4.append(X_star[i])
        u_t_n4.append(u_star[i])
        v_t_n4.append(v_star[i])
xt_t_n4 = np.array(xt_t_n4) # (512,2)
u_t_n4 = np.array(u_t_n4)
v_t_n4 = np.array(v_t_n4)

xt_b1=[] # 第一部分边界值
u_b1=[]
v_b1=[]
for i in range(205312):
    if (X_star[i][1] == -4 or X_star[i][1] == 4) and (X_star[i][0] <= -2 and X_star[i][0] >= -4):
        xt_b1.append(X_star[i])
        u_b1.append(u_star[i])
        v_b1.append(v_star[i])
xt_b1 = np.array(xt_b1) # (202,2)
u_b1 = np.array(u_b1)
v_b1 = np.array(v_b1)

xt_ib1=np.vstack((xt_t_n4,xt_b1)) #把边界值和初始值合并到一起训练
xt_ib1_tensor=torch.tensor(xt_ib1,dtype=torch.float).to(device)
u_ib1=np.vstack((u_t_n4,u_b1))
u_ib1_tensor=torch.tensor(u_ib1,dtype=torch.float).to(device)
v_ib1=np.vstack((v_t_n4,v_b1))
v_ib1_tensor=torch.tensor(v_ib1,dtype=torch.float).to(device)

samples=lhs(2,2000)
x_c1=samples[:,0:1]*8-4
t_c1=samples[:,1:2]*2-4
xt_c1=np.hstack((t_c1,x_c1))
xt_c1_tensor=torch.tensor(xt_c1, dtype=torch.float,requires_grad=True).to(device)

"""第二部分"""
xt_t_n2 = []  # 初始值t=-2
u_t_n2 = []
v_t_n2 = []
for i in range(205312):
    if X_star[i][0] == -2:
        xt_t_n2.append(X_star[i])
        u_t_n2.append(u_star[i])
        v_t_n2.append(v_star[i])
xt_t_n2 = np.array(xt_t_n2) # (512,2)
u_t_n2 = np.array(u_t_n2)
v_t_n2 = np.array(v_t_n2)

xt_b2=[] # 第二部分边界值
u_b2=[]
v_b2=[]
for i in range(205312):
    if (X_star[i][1] == -4 or X_star[i][1] == 4) and (X_star[i][0] <= -0.5 and X_star[i][0] >= -2):
        xt_b2.append(X_star[i])
        u_b2.append(u_star[i])
        v_b2.append(v_star[i])
xt_b2 = np.array(xt_b2) # (202,2)
u_b2 = np.array(u_b2)
v_b2 = np.array(v_b2)

xt_ib2=np.vstack((xt_t_n2,xt_b2)) #把边界值和初始值合并到一起训练
xt_ib2_tensor=torch.tensor(xt_ib2,dtype=torch.float).to(device)
u_ib2=np.vstack((u_t_n2,u_b2))
u_ib2_tensor=torch.tensor(u_ib2,dtype=torch.float).to(device)
v_ib2=np.vstack((v_t_n2,v_b2))
v_ib2_tensor=torch.tensor(v_ib2,dtype=torch.float).to(device)

samples=lhs(2,2500)
x_c2=samples[:,0:1]*8-4
t_c2=samples[:,1:2]*(1.5)-2
xt_c2=np.hstack((t_c2,x_c2))
xt_c2_tensor=torch.tensor(xt_c2, dtype=torch.float,requires_grad=True).to(device)

"""第三部分"""
xt_t_n05 = []  # 初始值t=-0.5
u_t_n05 = []
v_t_n05 = []
for i in range(205312):
    if X_star[i][0] == -0.5:
        xt_t_n05.append(X_star[i])
        u_t_n05.append(u_star[i])
        v_t_n05.append(v_star[i])
xt_t_n05 = np.array(xt_t_n05) # (512,2)
u_t_n05 = np.array(u_t_n05)
v_t_n05 = np.array(v_t_n05)

xt_b3=[] # 第三部分边界值
u_b3=[]
v_b3=[]
for i in range(205312):
    if (X_star[i][1] == -4 or X_star[i][1] == 4) and (X_star[i][0] <= 0.5 and X_star[i][0] >= -0.5):
        xt_b3.append(X_star[i])
        u_b3.append(u_star[i])
        v_b3.append(v_star[i])
xt_b3 = np.array(xt_b3) # (202,2)
u_b3 = np.array(u_b3)
v_b3 = np.array(v_b3)

xt_ib3=np.vstack((xt_t_n05,xt_b3)) #把边界值和初始值合并到一起训练
xt_ib3_tensor=torch.tensor(xt_ib3,dtype=torch.float).to(device)
u_ib3=np.vstack((u_t_n05,u_b3))
u_ib3_tensor=torch.tensor(u_ib3,dtype=torch.float).to(device)
v_ib3=np.vstack((v_t_n05,v_b3))
v_ib3_tensor=torch.tensor(v_ib3,dtype=torch.float).to(device)

samples=lhs(2,3000)
x_c3=samples[:,0:1]*8-4
t_c3=samples[:,1:2]-0.5
xt_c3=np.hstack((t_c3,x_c3))
xt_c3_tensor=torch.tensor(xt_c3, dtype=torch.float,requires_grad=True).to(device)

"""第四部分"""
xt_t_p05 = []  # 初始值t=0.5
u_t_p05 = []
v_t_p05 = []
for i in range(205312):
    if X_star[i][0] == 0.5:
        xt_t_p05.append(X_star[i])
        u_t_p05.append(u_star[i])
        v_t_p05.append(v_star[i])
xt_t_p05 = np.array(xt_t_p05) # (512,2)
u_t_p05 = np.array(u_t_p05)
v_t_p05 = np.array(v_t_p05)

xt_b4=[] # 第四部分边界值
u_b4=[]
v_b4=[]
for i in range(205312):
    if (X_star[i][1] == -4 or X_star[i][1] == 4) and (X_star[i][0] <= 2 and X_star[i][0] >= 0.5):
        xt_b4.append(X_star[i])
        u_b4.append(u_star[i])
        v_b4.append(v_star[i])
xt_b4 = np.array(xt_b4) # (202,2)
u_b4 = np.array(u_b4)
v_b4 = np.array(v_b4)

xt_ib4=np.vstack((xt_t_p05,xt_b4)) #把边界值和初始值合并到一起训练
xt_ib4_tensor=torch.tensor(xt_ib4,dtype=torch.float).to(device)
u_ib4=np.vstack((u_t_p05,u_b4))
u_ib4_tensor=torch.tensor(u_ib4,dtype=torch.float).to(device)
v_ib4=np.vstack((v_t_p05,v_b4))
v_ib4_tensor=torch.tensor(v_ib4,dtype=torch.float).to(device)

samples=lhs(2,3500)
x_c4=samples[:,0:1]*8-4
t_c4=samples[:,1:2]*(1.5)+0.5
xt_c4=np.hstack((t_c4,x_c4))
xt_c4_tensor=torch.tensor(xt_c4, dtype=torch.float,requires_grad=True).to(device)

"""第五部分"""
xt_t_p2 = []  # 初始值t=2
u_t_p2 = []
v_t_p2 = []
for i in range(205312):
    if X_star[i][0] == 2:
        xt_t_p2.append(X_star[i])
        u_t_p2.append(u_star[i])
        v_t_p2.append(v_star[i])
xt_t_p2 = np.array(xt_t_p2) # (512,2)
u_t_p2 = np.array(u_t_p2)
v_t_p2 = np.array(v_t_p2)

xt_b5=[] # 第五部分边界值
u_b5=[]
v_b5=[]
for i in range(205312):
    if (X_star[i][1] == -4 or X_star[i][1] == 4) and (X_star[i][0] <= 4 and X_star[i][0] >= 2):
        xt_b5.append(X_star[i])
        u_b5.append(u_star[i])
        v_b5.append(v_star[i])
xt_b5 = np.array(xt_b5) # (202,2)
u_b5 = np.array(u_b5)
v_b5 = np.array(v_b5)

xt_ib5=np.vstack((xt_t_p2,xt_b5)) #把边界值和初始值合并到一起训练
xt_ib5_tensor=torch.tensor(xt_ib5,dtype=torch.float).to(device)
u_ib5=np.vstack((u_t_p2,u_b5))
u_ib5_tensor=torch.tensor(u_ib5,dtype=torch.float).to(device)
v_ib5=np.vstack((v_t_p2,v_b5))
v_ib5_tensor=torch.tensor(v_ib5,dtype=torch.float).to(device)

samples=lhs(2,2000)
x_c5=samples[:,0:1]*8-4
t_c5=samples[:,1:2]*2+2
xt_c5=np.hstack((t_c5,x_c5))
xt_c5_tensor=torch.tensor(xt_c5, dtype=torch.float,requires_grad=True).to(device)

class ResBlock(nn.Module):
    def __init__(self,):
        super(ResBlock,self).__init__()
        self.fc=nn.Linear(40,40)
        self.tanh=nn.Tanh()
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    def forward(self,x):
        res=x
        x=self.tanh(self.fc(x))
        return (x*res+res)
class TDD(nn.Module):
    def __init__(self,):
        super(TDD,self).__init__()
        self.input=nn.Linear(2,40)
        self.tanh=nn.Tanh()
        self.output=nn.Linear(40,2)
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
    
tdd1=TDD().to(device)
tdd2=TDD().to(device)
tdd3=TDD().to(device)
tdd4=TDD().to(device)
tdd5=TDD().to(device)
mse=nn.MSELoss()

optimizer1=torch.optim.AdamW(
    tdd1.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer2=torch.optim.AdamW(
    tdd2.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer3=torch.optim.AdamW(
    tdd3.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer4=torch.optim.AdamW(
    tdd4.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer5=torch.optim.AdamW(
    tdd5.parameters(),
    lr=0.001,
    weight_decay=0.01
)

def residual_f(collocation_points,Net):
    u=Net(collocation_points)[:,0:1]
    v=Net(collocation_points)[:,1:2]

    grad_u = torch.autograd.grad(
        u, 
        collocation_points,
        grad_outputs=torch.ones_like(u),
        create_graph=True, 
        retain_graph=True
    )[0]
    du_dt = grad_u[:, 0:1]
    du_dx = grad_u[:, 1:2]
    
    grad_du_dx = torch.autograd.grad(du_dx,
        collocation_points,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True,
        retain_graph=True
    )[0]
    d2u_dx2 = grad_du_dx[:, 1:2]

    grad_v = torch.autograd.grad(v,
        collocation_points,
        grad_outputs=torch.ones_like(v),
        create_graph=True, 
        retain_graph=True
    )[0]
    dv_dx = grad_v[:, 1:2]
    dv_dt = grad_v[:, 0:1]

    grad_dv_dx = torch.autograd.grad(dv_dx, 
        collocation_points,
        grad_outputs=torch.ones_like(dv_dx),
        create_graph=True, 
        retain_graph=True
    )[0]
    d2v_dx2 = grad_dv_dx[:, 1:2]
    f_u = du_dt + 0.5 * d2v_dx2 + (u ** 2 + v ** 2) * v
    f_v = dv_dt - 0.5 * d2u_dx2 - (u ** 2 + v ** 2) * u
    res_ = mse(f_u, torch.zeros_like(f_u))+mse(f_v,torch.zeros_like(f_v))
    return res_

def train_one_net(xt_ib_train,u_true,v_true,xt_internal,net,optimizer,name):
    net.train()
    for epoch in range(30):
        optimizer.zero_grad()
        output=net(xt_ib_train)
        loss_ib=mse(output[:,0:1],u_true)+mse(output[:,1:2],v_true)
        loss_f=residual_f(xt_internal,net)
        loss=loss_f+loss_ib
        loss.backward()
        optimizer.step()
        print(f'正在训练第{name}个神经网络 , epoch: {epoch} , loss: {loss.item()}')
        
train_one_net(xt_ib1_tensor,u_ib1_tensor,v_ib1_tensor,xt_c1_tensor,tdd1,optimizer1,1)    
train_one_net(xt_ib2_tensor,u_ib2_tensor,v_ib2_tensor,xt_c2_tensor,tdd2,optimizer2,2)        
train_one_net(xt_ib3_tensor,u_ib3_tensor,v_ib3_tensor,xt_c3_tensor,tdd3,optimizer3,3)        
train_one_net(xt_ib4_tensor,u_ib4_tensor,v_ib4_tensor,xt_c4_tensor,tdd4,optimizer4,4)        
train_one_net(xt_ib5_tensor,u_ib5_tensor,v_ib5_tensor,xt_c5_tensor,tdd5,optimizer5,5)        
tdd1.cpu()  
tdd2.cpu()    
tdd3.cpu()    
tdd4.cpu()    
tdd5.cpu()    

uv_pred=np.zeros_like(X_star)
with torch.no_grad():
    for i in range(X_star.shape[0]):
        if X_star[i][0]>=-4 and X_star[i][0]< -2:
            xt_test_tensor=torch.tensor(X_star[i], dtype=torch.float)
            uv_pred[i]=tdd1(xt_test_tensor).numpy()
        elif X_star[i][0]>=-2 and X_star[i][0] < -0.5:
            xt_test_tensor=torch.tensor(X_star[i], dtype=torch.float)
            uv_pred[i]=tdd2(xt_test_tensor).numpy()
        elif X_star[i][0]>= -0.5 and X_star[i][0] < 0.5:
            xt_test_tensor=torch.tensor(X_star[i], dtype=torch.float)
            uv_pred[i]=tdd3(xt_test_tensor).numpy()
        elif X_star[i][0]>= 0.5 and X_star[i][0] < 2:
            xt_test_tensor=torch.tensor(X_star[i], dtype=torch.float)
            uv_pred[i]=tdd4(xt_test_tensor).numpy()
        else:
            xt_test_tensor=torch.tensor(X_star[i], dtype=torch.float)
            uv_pred[i]=tdd5(xt_test_tensor).numpy()
u_pred=uv_pred[:,0:1]
v_pred=uv_pred[:,1:2]
h_pred=np.sqrt(u_pred**2+v_pred**2).reshape(512,401)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=[15, 5])
a1 = ax1.pcolormesh(X, T, Exact_h, shading='auto', cmap='viridis')
fig.colorbar(a1, ax=ax1)
a2 = ax2.pcolormesh(X, T, h_pred, shading='auto', cmap='viridis')
fig.colorbar(a2, ax=ax2)
a3 = ax3.pcolormesh(X, T, np.abs(Exact_h - h_pred), shading='auto', cmap='viridis')
fig.colorbar(a3, ax=ax3)
plt.show()


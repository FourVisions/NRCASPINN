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
Q = data['q_mat']# (512, 401)
U = np.real(Q)
V = np.imag(Q)
H = np.sqrt(U ** 2 + V ** 2)

t1=t[0:101]   #(101,)
t2=t[100:176] #(76,)
t3=t[175:226] #(51,)
t4=t[225:301] #(76,)
t5=t[300:401] #(101,)

T, X = np.meshgrid(t, x) # (512, 401)
"""以下构造训练集"""
"""第一部分"""
# 初值
t1i=T[:,0:1]
x1i=X[:,0:1]
u1i=U[:,0:1]
v1i=V[:,0:1]
tx1i=np.hstack((t1i,x1i))
# 上边界
t1bu=T[0:1,0:101].reshape(-1,1)
x1bu=X[0:1,0:101].reshape(-1,1)
u1bu=U[0:1,0:101].reshape(-1,1)
v1bu=V[0:1,0:101].reshape(-1,1)
# 下边界
t1bl=T[511:512,0:101].reshape(-1,1)
x1bl=X[511:512,0:101].reshape(-1,1)
u1bl=U[511:512,0:101].reshape(-1,1)
v1bl=V[511:512,0:101].reshape(-1,1)
t1b=np.vstack((t1bu,t1bl)) #(202,1)
x1b=np.vstack((x1bu,x1bl))
u1b=np.vstack((u1bu,u1bl))
v1b=np.vstack((v1bu,v1bl))
tx1b=np.hstack((t1b,x1b))
# IB
tx1ib=np.vstack((tx1i,tx1b))
u1ib=np.vstack((u1i,u1b))
v1ib=np.vstack((v1i,v1b))
tx1ib_tensor=torch.tensor(tx1ib,dtype=torch.float).to(device)
u1ib_tensor=torch.tensor(u1ib,dtype=torch.float).to(device)
v1ib_tensor=torch.tensor(v1ib,dtype=torch.float).to(device)
# 配置点
samples=lhs(2,2000)
t1c=samples[:,0:1]*2-4
x1c=samples[:,1:2]*8-4
tx1c=np.hstack((t1c,x1c))
tx1c_tensor=torch.tensor(tx1c, dtype=torch.float,requires_grad=True).to(device)
# interface
t1f=T[:,100:101]
x1f=X[:,100:101]
u1f=U[:,100:101]
v1f=V[:,100:101]
tx1f=np.hstack((t1f,x1f))
u1f_tensor=torch.tensor(u1f,dtype=torch.float).to(device)
v1f_tensor=torch.tensor(v1f,dtype=torch.float).to(device)
tx1f_tensor=torch.tensor(tx1f,dtype=torch.float).to(device)

"""第二部分"""
# 初值
t2i=T[:,100:101]
x2i=X[:,100:101]
u2i=U[:,100:101]
v2i=V[:,100:101]
tx2i=np.hstack((t2i,x2i))
# 上边界
t2bu=T[0:1,100:176].reshape(-1,1)
x2bu=X[0:1,100:176].reshape(-1,1)
u2bu=U[0:1,100:176].reshape(-1,1)
v2bu=V[0:1,100:176].reshape(-1,1)
# 下边界
t2bl=T[511:512,100:176].reshape(-1,1)
x2bl=X[511:512,100:176].reshape(-1,1)
u2bl=U[511:512,100:176].reshape(-1,1)
v2bl=V[511:512,100:176].reshape(-1,1)
t2b=np.vstack((t2bu,t2bl)) #(202,1)
x2b=np.vstack((x2bu,x2bl))
u2b=np.vstack((u2bu,u2bl))
v2b=np.vstack((v2bu,v2bl))
tx2b=np.hstack((t2b,x2b))
# IB
tx2ib=np.vstack((tx2i,tx2b))
u2ib=np.vstack((u2i,u2b))
v2ib=np.vstack((v2i,v2b))
tx2ib_tensor=torch.tensor(tx2ib,dtype=torch.float).to(device)
u2ib_tensor=torch.tensor(u2ib,dtype=torch.float).to(device)
v2ib_tensor=torch.tensor(v2ib,dtype=torch.float).to(device)
# 配置点
samples=lhs(2,2500)
t2c=samples[:,0:1]*(1.5)-2
x2c=samples[:,1:2]*8-4
tx2c=np.hstack((t2c,x2c))
tx2c_tensor=torch.tensor(tx2c, dtype=torch.float,requires_grad=True).to(device)
# interface
t2f=T[:,175:176]
x2f=X[:,175:176]
u2f=U[:,175:176]
v2f=V[:,175:176]
tx2f=np.hstack((t2f,x2f))
u2f_tensor=torch.tensor(u2f,dtype=torch.float).to(device)
v2f_tensor=torch.tensor(v2f,dtype=torch.float).to(device)
tx2f_tensor=torch.tensor(tx2f,dtype=torch.float).to(device)
"""第三部分"""
# 初值
t3i=T[:,175:176]
x3i=X[:,175:176]
u3i=U[:,175:176]
v3i=V[:,175:176]
tx3i=np.hstack((t3i,x3i))

# 上边界
t3bu=T[0:1,175:226].reshape(-1,1)
x3bu=X[0:1,175:226].reshape(-1,1)
u3bu=U[0:1,175:226].reshape(-1,1)
v3bu=V[0:1,175:226].reshape(-1,1)
# 下边界
t3bl=T[511:512,175:226].reshape(-1,1)
x3bl=X[511:512,175:226].reshape(-1,1)
u3bl=U[511:512,175:226].reshape(-1,1)
v3bl=V[511:512,175:226].reshape(-1,1)
t3b=np.vstack((t3bu,t3bl)) #(202,1)
x3b=np.vstack((x3bu,x3bl))
u3b=np.vstack((u3bu,u3bl))
v3b=np.vstack((v3bu,v3bl))
tx3b=np.hstack((t3b,x3b))
# IB
tx3ib=np.vstack((tx3i,tx3b))
u3ib=np.vstack((u3i,u3b))
v3ib=np.vstack((v3i,v3b))
tx3ib_tensor=torch.tensor(tx3ib,dtype=torch.float).to(device)
u3ib_tensor=torch.tensor(u3ib,dtype=torch.float).to(device)
v3ib_tensor=torch.tensor(v3ib,dtype=torch.float).to(device)
# 配置点
samples=lhs(2,3000)
t3c=samples[:,0:1] - 0.5
x3c=samples[:,1:2]*8-4
tx3c=np.hstack((t3c,x3c))
tx3c_tensor=torch.tensor(tx3c, dtype=torch.float,requires_grad=True).to(device)
# interface
t3f=T[:,225:226]
x3f=X[:,225:226]
u3f=U[:,225:226]
v3f=V[:,225:226]
tx3f=np.hstack((t3f,x3f))
u3f_tensor=torch.tensor(u3f,dtype=torch.float).to(device)
v3f_tensor=torch.tensor(v3f,dtype=torch.float).to(device)
tx3f_tensor=torch.tensor(tx3f,dtype=torch.float).to(device)
# G
t3g=T[127:385,175:226].flatten()[:,None]
x3g=X[127:385,175:226].flatten()[:,None]
u3g=U[127:385,175:226].flatten()[:,None]
v3g=V[127:385,175:226].flatten()[:,None]
tx3g=np.hstack((t3g,x3g))

idx_g = np.random.choice(tx3g.shape[0],50,replace=False)
tx3g = tx3g[idx_g,:]
u3g = u3g[idx_g,:]
v3g = v3g[idx_g,:]

u3g_tensor=torch.tensor(u3g,dtype=torch.float).to(device)
v3g_tensor=torch.tensor(v3g,dtype=torch.float).to(device)
tx3g_tensor=torch.tensor(tx3g,dtype=torch.float).to(device)
"""第四部分"""
# 初值
t4i=T[:,225:226]
x4i=X[:,225:226]
u4i=U[:,225:226]
v4i=V[:,225:226]
tx4i=np.hstack((t4i,x4i))
# 上边界
t4bu=T[0:1,225:301].reshape(-1,1)
x4bu=X[0:1,225:301].reshape(-1,1)
u4bu=U[0:1,225:301].reshape(-1,1)
v4bu=V[0:1,225:301].reshape(-1,1)
# 下边界
t4bl=T[511:512,225:301].reshape(-1,1)
x4bl=X[511:512,225:301].reshape(-1,1)
u4bl=U[511:512,225:301].reshape(-1,1)
v4bl=V[511:512,225:301].reshape(-1,1)
t4b=np.vstack((t4bu,t4bl)) #(202,1)
x4b=np.vstack((x4bu,x4bl))
u4b=np.vstack((u4bu,u4bl))
v4b=np.vstack((v4bu,v4bl))
tx4b=np.hstack((t4b,x4b))
# IB
tx4ib=np.vstack((tx4i,tx4b))
u4ib=np.vstack((u4i,u4b))
v4ib=np.vstack((v4i,v4b))
tx4ib_tensor=torch.tensor(tx4ib,dtype=torch.float).to(device)
u4ib_tensor=torch.tensor(u4ib,dtype=torch.float).to(device)
v4ib_tensor=torch.tensor(v4ib,dtype=torch.float).to(device)
# 配置点
samples=lhs(2,3500)
t4c=samples[:,0:1]*(1.5)+0.5
x4c=samples[:,1:2]*8-4
tx4c=np.hstack((t4c,x4c))
tx4c_tensor=torch.tensor(tx4c, dtype=torch.float,requires_grad=True).to(device)
# interface
t4f=T[:,300:301]
x4f=X[:,300:301]
u4f=U[:,300:301]
v4f=V[:,300:301]
tx4f=np.hstack((t4f,x4f))
u4f_tensor=torch.tensor(u4f,dtype=torch.float).to(device)
v4f_tensor=torch.tensor(v4f,dtype=torch.float).to(device)
tx4f_tensor=torch.tensor(tx4f,dtype=torch.float).to(device)
"""第五部分"""
# 初值
t5i=T[:,300:301]
x5i=X[:,300:301]
u5i=U[:,300:301]
v5i=V[:,300:301]
tx5i=np.hstack((t5i,x5i))
# 上边界
t5bu=T[0:1,300:401].reshape(-1,1)
x5bu=X[0:1,300:401].reshape(-1,1)
u5bu=U[0:1,300:401].reshape(-1,1)
v5bu=V[0:1,300:401].reshape(-1,1)
# 下边界
t5bl=T[511:512,300:401].reshape(-1,1)
x5bl=X[511:512,300:401].reshape(-1,1)
u5bl=U[511:512,300:401].reshape(-1,1)
v5bl=V[511:512,300:401].reshape(-1,1)
t5b=np.vstack((t5bu,t5bl)) #(202,1)
x5b=np.vstack((x5bu,x5bl))
u5b=np.vstack((u5bu,u5bl))
v5b=np.vstack((v5bu,v5bl))
tx5b=np.hstack((t5b,x5b))
# IB
tx5ib=np.vstack((tx5i,tx5b))
u5ib=np.vstack((u5i,u5b))
v5ib=np.vstack((v5i,v5b))
tx5ib_tensor=torch.tensor(tx5ib,dtype=torch.float).to(device)
u5ib_tensor=torch.tensor(u5ib,dtype=torch.float).to(device)
v5ib_tensor=torch.tensor(v5ib,dtype=torch.float).to(device)
# 配置点
samples=lhs(2,2000)
t5c=samples[:,0:1]*2+2
x5c=samples[:,1:2]*8-4
tx5c=np.hstack((t5c,x5c))
tx5c_tensor=torch.tensor(tx5c, dtype=torch.float,requires_grad=True).to(device)
# interface
t5f=T[:,400:401]
x5f=X[:,400:401]
u5f=U[:,400:401]
v5f=V[:,400:401]
tx5f=np.hstack((t5f,x5f))
u5f_tensor=torch.tensor(u5f,dtype=torch.float).to(device)
v5f_tensor=torch.tensor(v5f,dtype=torch.float).to(device)
tx5f_tensor=torch.tensor(tx5f,dtype=torch.float).to(device)
"""以下构造测试集"""
tx_test = np.hstack((T.flatten()[:, None], X.flatten()[:, None])) # (205312,2)

class ResBlock(nn.Module):
    def __init__(self,):
        super(ResBlock,self).__init__()
        self.fc=nn.Linear(80,80)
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
        self.input=nn.Linear(2,80)
        self.tanh=nn.Tanh()
        self.output=nn.Linear(80,2)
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

optimizer1a=torch.optim.AdamW(
    tdd1.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer1l=torch.optim.LBFGS(
    tdd1.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
)
optimizer2a=torch.optim.AdamW(
    tdd2.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer2l=torch.optim.LBFGS(
    tdd2.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
)
optimizer3a=torch.optim.AdamW(
    tdd3.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer3l=torch.optim.LBFGS(
    tdd3.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
)
optimizer4a=torch.optim.AdamW(
    tdd4.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer4l=torch.optim.LBFGS(
    tdd4.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
)
optimizer5a=torch.optim.AdamW(
    tdd5.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer5l=torch.optim.LBFGS(
    tdd5.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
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
    dv_dt = grad_v[:, 0:1]
    dv_dx = grad_v[:, 1:2]
    
    grad_dv_dx = torch.autograd.grad(dv_dx, 
        collocation_points,
        grad_outputs=torch.ones_like(dv_dx),
        create_graph=True, 
        retain_graph=True
    )[0]
    d2v_dx2 = grad_dv_dx[:, 1:2]
    f_u = du_dt + 0.5 * d2v_dx2 + (u ** 2 + v ** 2) * v
    f_v = dv_dt - 0.5 * d2u_dx2 - (u ** 2 + v ** 2) * u
    res1 = mse(f_u, torch.zeros_like(f_u))
    res2 = mse(f_v, torch.zeros_like(f_v))
    return torch.sqrt(res1**2+res2**2)

def train_one_net(tx_ib_train,u_ib_true,v_ib_true,tx_f_train,u_f_true,v_f_true,tx_internal,net,optimizer_a,optimizer_l,subidx,tx_g_train=None,u_g_true=None,v_g_true=None):
    net.train()
    #adam优化器
    for epoch in range(5000):
        optimizer_a.zero_grad()
        output_ib=net(tx_ib_train)
        output_f=net(tx_f_train)
        loss_ib=mse(output_ib[:,0:1],u_ib_true)+mse(output_ib[:,1:2],v_ib_true)
        loss_f=mse(output_f[:,0:1],u_f_true)+mse(output_f[:,1:2],v_f_true)
        loss_c=residual_f(tx_internal,net)
        loss=loss_c+loss_ib+loss_f
        if (tx_g_train!=None):
            output_g=net(tx_g_train)
            loss_g=mse(output_g[:,0:1],u_g_true)+mse(output_g[:,1:2],v_g_true)
            loss+=loss_g
        loss.backward()
        optimizer_a.step()
        print(f'正在使用Adam训练第{subidx}个神经网络 , epoch: {epoch} , loss: {loss.item()}')
        if loss.item() <0.01:
            break
    # LBFGS优化器
    iteration = 0
    prev_iter = -1
    def closure():
        nonlocal iteration, prev_iter
        optimizer_l.zero_grad()
        output_ib=net(tx_ib_train)
        output_f=net(tx_f_train)
        loss_ib=mse(output_ib[:,0:1],u_ib_true)+mse(output_ib[:,1:2],v_ib_true)
        loss_f=mse(output_f[:,0:1],u_f_true)+mse(output_f[:,1:2],v_f_true)
        loss_c=residual_f(tx_internal,net)
        loss=loss_c+loss_ib+loss_f
        if (tx_g_train!=None):
            output_g=net(tx_g_train)
            loss_g=mse(output_g[:,0:1],u_g_true)+mse(output_g[:,1:2],v_g_true)
            loss+=loss_g
        loss.backward()
        # 获取当前内部迭代次数
        current_iter = optimizer_l.state_dict()['state'][0].get('n_iter', 0)
        # 只有当迭代次数变化时才打印
        if current_iter != prev_iter:
            prev_iter = current_iter
            iteration += 1
            print(f"正在使用LBFGS训练第{subidx}个神经网络 , Iteration {iteration}: Loss = {loss.item()}")
        return loss

    # 运行优化
    print("Starting L-BFGS optimization...")
    final_loss = optimizer_l.step(closure)
    print("\nOptimization finished!")
    print(f"Final loss: {final_loss.item():.8f}")
    print(f"Total internal iterations: {iteration}")    
    



train_one_net(tx1ib_tensor,u1ib_tensor,v1ib_tensor,tx1f_tensor,u1f_tensor,v1f_tensor,tx1c_tensor,tdd1,optimizer1a,optimizer1l,1,)    
train_one_net(tx2ib_tensor,u2ib_tensor,v2ib_tensor,tx2f_tensor,u2f_tensor,v2f_tensor,tx2c_tensor,tdd2,optimizer2a,optimizer2l,2,)        
train_one_net(tx3ib_tensor,u3ib_tensor,v3ib_tensor,tx3f_tensor,u3f_tensor,v3f_tensor,tx3c_tensor,tdd3,optimizer3a,optimizer3l,3,)        
train_one_net(tx4ib_tensor,u4ib_tensor,v4ib_tensor,tx4f_tensor,u4f_tensor,v4f_tensor,tx4c_tensor,tdd4,optimizer4a,optimizer4l,4,)        
train_one_net(tx5ib_tensor,u5ib_tensor,v5ib_tensor,tx5f_tensor,u5f_tensor,v5f_tensor,tx5c_tensor,tdd5,optimizer5a,optimizer5l,5,)    


tdd1.cpu()  
tdd2.cpu()    
tdd3.cpu()    
tdd4.cpu()    
tdd5.cpu()    

uv_pred=np.zeros_like(tx_test)
with torch.no_grad():
    for i in range(tx_test.shape[0]):
        if tx_test[i][0]>=-4 and tx_test[i][0]< -2:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=tdd1(tx_test_tensor).numpy()
        elif tx_test[i][0] == -2:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=(tdd1(tx_test_tensor).numpy()+tdd2(tx_test_tensor).numpy())/2
        elif tx_test[i][0]> -2 and tx_test[i][0] < -0.5:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=tdd2(tx_test_tensor).numpy()
        elif tx_test[i][0] == -0.5:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=(tdd2(tx_test_tensor).numpy()+tdd3(tx_test_tensor).numpy())/2
        elif tx_test[i][0]> -0.5 and tx_test[i][0] < 0.5:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=tdd3(tx_test_tensor).numpy()
        elif tx_test[i][0] == 0.5:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=(tdd3(tx_test_tensor).numpy()+tdd4(tx_test_tensor).numpy())/2
        elif tx_test[i][0]> 0.5 and tx_test[i][0] < 2:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=tdd4(tx_test_tensor).numpy()
        elif tx_test[i][0] == 2:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=(tdd4(tx_test_tensor).numpy()+tdd5(tx_test_tensor).numpy())/2
        else:
            tx_test_tensor=torch.tensor(tx_test[i], dtype=torch.float)
            uv_pred[i]=tdd5(tx_test_tensor).numpy()
        print(f"第{i}个计算完成")
u_pred=uv_pred[:,0:1]
v_pred=uv_pred[:,1:2]
h_pred=np.sqrt(u_pred**2+v_pred**2).reshape(-1,401)


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=[15, 5])
a1 = ax1.pcolormesh(T, X, H, shading='auto', cmap='viridis')
fig.colorbar(a1, ax=ax1)
a2 = ax2.pcolormesh(T, X, h_pred, shading='auto', cmap='viridis')
fig.colorbar(a2, ax=ax2)
a3 = ax3.pcolormesh(T, X, np.abs(H - h_pred), shading='auto', cmap='viridis')
fig.colorbar(a3, ax=ax3)
plt.show()


import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset,DataLoader
from pyDOE import lhs


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.init()  # 显式初始化 CUDA 上下文

data=scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/rogue1.mat')
############################################################################
#初值点和边界点
############################################################################
X=np.linspace(-4,4,65)
Y=np.linspace(-4,4,65)
T=np.linspace(-1,1,65)
X_,Y_,T_=np.meshgrid(X,Y,T)

X=X_.flatten()[:,None]
Y=Y_.flatten()[:,None]
T=T_.flatten()[:,None]

xyt=np.hstack((X,Y,T)) #(131072, 3)

tt = data['tt']
t0_index = np.where(tt[0,:]==0)
u_exact=np.real(data['u'])
u_t0=u_exact[:, :, t0_index].squeeze()

idx_init = np.where(xyt[:, 2]==-1)[0]
xyt_init = xyt[idx_init]#(4096, 3)
x_init=xyt_init[:,0:1]
y_init=xyt_init[:,1:2]
t_init=xyt_init[:,2:3]
u_init=4*((3*(y_init**2)+1-(x_init-1)**2)/((3*(y_init**2)+1+(x_init-1)**2)**2))

idx_bc_x_positive4 = np.where(xyt[:, 0]==4.0)[0]
xyt_bc_x_positive4 = xyt[idx_bc_x_positive4]#(2048, 3)
x_bc_x_positive4=xyt_bc_x_positive4[:,0:1]#(2048, 1)
y_bc_x_positive4=xyt_bc_x_positive4[:,1:2]
t_bc_x_positive4=xyt_bc_x_positive4[:,2:3]
def fun_u_bc_x_positive4(y,t):
    return 4*((3*(y**2)+1-(t+4)**2)/((3*(y**2)+1+(t+4)**2)**2))
u_bc_x_positive4=fun_u_bc_x_positive4(y_bc_x_positive4,t_bc_x_positive4)#(2048,1)

idx_bc_x_negative4 = np.where(xyt[:, 0]==-4.0)[0]
xyt_bc_x_negative4 = xyt[idx_bc_x_negative4]#(2048,3)
x_bc_x_negative4=xyt_bc_x_negative4[:,0:1]
y_bc_x_negative4=xyt_bc_x_negative4[:,1:2]
t_bc_x_negative4=xyt_bc_x_negative4[:,2:3]
def fun_u_bc_x_negative4(y,t):
    return 4*((3*(y**2)+1-(t-4)**2)/((3*(y**2)+1+(t-4)**2)**2))
u_bc_x_negative4=fun_u_bc_x_negative4(y_bc_x_negative4,t_bc_x_negative4)#(2048,1)

idx_bc_y_positive4 = np.where((xyt[:, 1]==4.0))[0]
xyt_bc_y_positive4 = xyt[idx_bc_y_positive4]#(2048,3)
x_bc_y_positive4=xyt_bc_y_positive4[:,0:1]
y_bc_y_positive4=xyt_bc_y_positive4[:,1:2]
t_bc_y_positive4=xyt_bc_y_positive4[:,2:3]
def fun_u_bc_y_positive4(x,t):
    return 4 * ((49 - (t + x) ** 2) / ((49+(t + x) ** 2) ** 2))
u_bc_y_positive4=fun_u_bc_y_positive4(x_bc_y_positive4,t_bc_y_positive4)#(2048,1)

idx_bc_y_negative4 = np.where((xyt[:, 1]==-4.0))[0]
xyt_bc_y_negative4 = xyt[idx_bc_y_negative4]#(2048,3)
x_bc_y_negative4=xyt_bc_y_negative4[:,0:1]
y_bc_y_negative4=xyt_bc_y_negative4[:,1:2]
t_bc_y_negative4=xyt_bc_y_negative4[:,2:3]
def fun_u_bc_y_negative4(x,t):
    return 4 * ((49 - (t + x) ** 2) / ((49 + (t + x) ** 2) ** 2))
u_bc_y_negative4=fun_u_bc_y_negative4(x_bc_y_negative4,t_bc_y_negative4)

x_bi=np.vstack((x_init,x_bc_x_positive4,x_bc_x_negative4,x_bc_y_positive4,x_bc_y_negative4))#(12288, 1)
y_bi=np.vstack((y_init,y_bc_x_positive4,y_bc_x_negative4,y_bc_y_positive4,y_bc_y_negative4))
t_bi=np.vstack((t_init,t_bc_x_positive4,t_bc_x_negative4,t_bc_y_positive4,t_bc_y_negative4))
u_bi=np.vstack((u_init,u_bc_x_positive4,u_bc_x_negative4,u_bc_y_positive4,u_bc_y_negative4))
############################################################################
#内部点，使用拉丁超立方采样
############################################################################
samples=lhs(3,1000)
x_c=samples[:,0:1]*8-4
y_c=samples[:,1:2]*8-4
t_c=samples[:,2:3]*2-1

############################################################################
#把所有的数据转换成tensor
############################################################################
xyt_bi=np.hstack((x_bi,y_bi,t_bi))
xyt_c=np.hstack((x_c,y_c,t_c))
xyt_bi_tensor=torch.tensor(xyt_bi,dtype=torch.float32).to(device)
u_bi_tensor=torch.tensor(u_bi,dtype=torch.float32).to(device)
train_dataset=TensorDataset(xyt_bi_tensor,u_bi_tensor)
train_loader=DataLoader(dataset=train_dataset,batch_size=512,shuffle=True)
xyt_c_tensor=torch.tensor(xyt_c,dtype=torch.float32,requires_grad=True).to(device)
############################################################################
#神经网络，十层，每层二十个神经元
############################################################################
class aspinns(nn.Module):
    def __init__(self,):
        super(aspinns,self).__init__()
        layers=[]
        layers.append(nn.Linear(3,20))
        layers.append(nn.Tanh())
        for _ in range(10):
            layers.append(nn.Linear(20,20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20,1))
        self.net=nn.Sequential(*layers)
    def forward(self,x):
        return self.net(x)

aspinn=aspinns().to(device)
mse=nn.MSELoss()
optimizer=torch.optim.Adam(aspinn.parameters(),lr=0.001)

def residual_f(collocation_points):
    u = aspinn(collocation_points)
    
    # 计算一阶导数
    grad_u = torch.autograd.grad(u, collocation_points,
                                grad_outputs=torch.ones_like(u),
                                create_graph=True, retain_graph=True)[0]
    du_dx = grad_u[:, 0:1]
    du_dy = grad_u[:, 1:2]
    du_dt = grad_u[:, 2:3]
    
    # 计算二阶导数
    grad_du_dx = torch.autograd.grad(du_dx, collocation_points,
                                    grad_outputs=torch.ones_like(du_dx),
                                    create_graph=True, retain_graph=True)[0]
    d2u_dx2 = grad_du_dx[:, 0:1]
    d2u_dtdx = grad_du_dx[:, 2:3]  # d²u/dt dx
    
    grad_du_dy = torch.autograd.grad(du_dy, collocation_points,
                                    grad_outputs=torch.ones_like(du_dy),
                                    create_graph=True, retain_graph=True)[0]
    d2u_dy2 = grad_du_dy[:, 1:2]
    
    # 计算三阶导数 (d³u/dx² dt)
    grad_d2u_dx2 = torch.autograd.grad(d2u_dx2, collocation_points,
                                      grad_outputs=torch.ones_like(d2u_dx2),
                                      create_graph=True, retain_graph=True)[0]
    d3u_dx2dt = grad_d2u_dx2[:, 2:3]
    
    # 计算四阶导数 (d⁴u/dx² dt dx)
    grad_d3u_dx2dt = torch.autograd.grad(d3u_dx2dt, collocation_points,
                                        grad_outputs=torch.ones_like(d3u_dx2dt),
                                        create_graph=True, retain_graph=True)[0]
    d4u_dx2dtdx = grad_d3u_dx2dt[:, 0:1]
    
    # 构建残差项
    res_ = d2u_dtdx + 2*d2u_dx2 - 6*du_dx*du_dx - 6 * u * d2u_dx2 - d4u_dx2dtdx + d2u_dy2
    res_mse_ = mse(res_, torch.zeros_like(res_))
    
    return res_, res_mse_

samples_fixed=lhs(3,100000)
x_c_fixed=samples_fixed[:,0:1]*8-4
y_c_fixed=samples_fixed[:,1:2]*8-4
t_c_fixed=samples_fixed[:,2:3]*2-1
xyt_c_fixed=np.hstack((x_c_fixed,y_c_fixed,t_c_fixed))
xyt_c_fixed_tensor=torch.tensor(xyt_c,dtype=torch.float32,requires_grad=True).to(device)

def RAR_D_sampling(k=2,c=0):
    res,_=residual_f(xyt_c_fixed_tensor)
    epsilon=torch.abs(res).detach().cpu().numpy()
    epsilon_k=epsilon**k
    mean_epsilon_k=np.mean(epsilon_k)
    p=epsilon_k/mean_epsilon_k+c
    p/=np.sum(p)
    p=p[:,0]
    new_points_indices=np.random.choice(len(xyt_c),size=1000,p=p,replace=False)
    new_points=xyt_c[new_points_indices]
    new_points_tensor=torch.tensor(new_points,dtype=torch.float32,requires_grad=True).to(device)
    return new_points_tensor
# for epoch in range(1000):
#     running_loss=0
#     aspinn.train()
#     for input ,label in train_loader:
#         optimizer.zero_grad()
#         output=aspinn(input)
#         res,res_mse=residual_f(xyt_c_tensor)
#         loss_bi=mse(output,label)
#         loss=res_mse+loss_bi
#         loss.backward()
#         optimizer.step()
#         running_loss+=loss.item()
#     avg_loss=running_loss/len(train_loader)
#     print(f'第{epoch+1}次，损失为{avg_loss}')
xyt_c_tensor_list=[xyt_c_tensor]
current_points = torch.cat(xyt_c_tensor_list, dim=0)
for epoch in range(10000):
    if (epoch>1000)&(epoch%1000==0):
        new_c_tensor=RAR_D_sampling()
        xyt_c_tensor_list.append(new_c_tensor)
    current_points = torch.cat(xyt_c_tensor_list, dim=0)
    aspinn.train()
    optimizer.zero_grad()
    output=aspinn(xyt_bi_tensor)
    res,res_mse=residual_f(current_points)
    loss_bi=mse(output,u_bi_tensor)
    loss=res_mse+loss_bi
    loss.backward()
    optimizer.step()
    avg_loss=loss.item()
    print(f'第{epoch+1}次，损失为{avg_loss}')

for epoch in range(10000):
    aspinn.train()
    optimizer.zero_grad()
    output=aspinn(xyt_bi_tensor)
    res,res_mse=residual_f(current_points)
    loss_bi=mse(output,u_bi_tensor)
    loss=res_mse+loss_bi
    loss.backward()
    optimizer.step()
    avg_loss=loss.item()
    print(f'第{epoch+10001}次，损失为{avg_loss}')

aspinn.eval()

x_test=np.linspace(-4,4,65)
y_test=np.linspace(-4,4,65)
X_test_,Y_test_=np.meshgrid(x_test,y_test)
X_test=X_test_.flatten()[:,None]
Y_test=Y_test_.flatten()[:,None]
xy_test=np.hstack((X_test,Y_test))
t_test=np.zeros((4225,1),dtype=float)

xyt_test=np.hstack((xy_test,t_test))
xyt_test_tensor=torch.tensor(xyt_test,dtype=torch.float32).to(device)

u_pred_tensor=aspinn(xyt_test_tensor)
u_pred=u_pred_tensor.detach().cpu().numpy()

fig = plt.figure(figsize=[15,5])
axes = fig.subplots(1,3, sharex=False, sharey=False)

img1 = axes[0].scatter(xyt_test[:,0:1],xyt_test[:,1:2], c=u_t0.flatten()[:, None], cmap='jet', vmax=5, vmin=0, s=5)
axes[0].set_title('Reference solution', fontsize=15)
axes[0].set_xlabel('x', fontsize=15)
axes[0].set_ylabel('y', fontsize=15)
plt.colorbar(img1, ax=axes[0])

img2 = axes[1].scatter(xyt_test[:,0:1],xyt_test[:,1:2], c=u_pred, cmap='jet', vmax=5, vmin=0, s=5)
axes[1].set_title('PINNs prediction', fontsize=15)
axes[1].set_xlabel('x', fontsize=15)
axes[1].set_ylabel('y', fontsize=15)
plt.colorbar(img2, ax=axes[1])

img3 = axes[2].scatter(xyt_test[:,0:1],xyt_test[:,1:2], c=u_t0.flatten()[:, None]-u_pred, cmap='seismic', vmax=0.01, vmin=-0.01,s=5)
axes[2].set_title('Error', fontsize=15)
axes[2].set_xlabel('x', fontsize=15)
axes[2].set_ylabel('y', fontsize=15)
plt.colorbar(img3, ax=axes[2])

plt.show()















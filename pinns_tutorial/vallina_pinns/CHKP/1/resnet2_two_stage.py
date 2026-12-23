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

############################################################################
############################################################################
data=scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/1/rogue1.mat')
datay=scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/1/rogue1_t-init.mat')

t=data['tt'].flatten()[:,None]
x=data['xx'].flatten()[:,None]
y=data['yy'].flatten()[:,None]
exact=data['u']#(65,65,65)
exact_init=datay['u']#(65,65)
X,Y,T=np.meshgrid(x,y,t)#(65,65,65)
A,B=np.meshgrid(x,y)#(65,65)

xyt_star=np.hstack((X.flatten()[:,None],Y.flatten()[:,None],T.flatten()[:,None]))#(274625,3)
u_star=exact.flatten()[:,None]#(274625,1)

xyt_t_negetive1=[]
u_t_negetive1=[]
for i in range(274625):
    if xyt_star[i][2]==-1:
        xyt_t_negetive1.append(xyt_star[i])
        u_t_negetive1.append(u_star[i])
xyt_t_negetive1=np.array(xyt_t_negetive1)
u_t_negetive1=np.array(u_t_negetive1)

xyt_x_negetive4=[]
u_x_negetive4=[]
for i in range(274625):
    if xyt_star[i][0]== -4:
        xyt_x_negetive4.append(xyt_star[i])
        u_x_negetive4.append(u_star[i])
xyt_x_negetive4=np.array(xyt_x_negetive4)
u_x_negetive4=np.array(u_x_negetive4)


xyt_x_positive4=[]
u_x_positive4=[]
for i in range(274625):
    if xyt_star[i][0]== 4:
        xyt_x_positive4.append(xyt_star[i])
        u_x_positive4.append(u_star[i])
xyt_x_positive4=np.array(xyt_x_positive4)
u_x_positive4=np.array(u_x_positive4)


xyt_y_negetive4=[]
u_y_negetive4=[]
for i in range(274625):
    if xyt_star[i][1]== -4:
        xyt_y_negetive4.append(xyt_star[i])
        u_y_negetive4.append(u_star[i])
xyt_y_negetive4=np.array(xyt_y_negetive4)
u_y_negetive4=np.array(u_y_negetive4)


xyt_y_positive4=[]
u_y_positive4=[]
for i in range(274625):
    if xyt_star[i][1]== 4:
        xyt_y_positive4.append(xyt_star[i])
        u_y_positive4.append(u_star[i])
xyt_y_positive4=np.array(xyt_y_positive4)
u_y_positive4=np.array(u_y_positive4)
########################################################   
xyt_g=[]
u_g=[]
for i in range(274625):
    if (-1<xyt_star[i][0]<1) and (-1<xyt_star[i][1]<1) and (xyt_star[i][2]!=0):#去除t=0的点
        xyt_g.append(xyt_star[i])
        u_g.append(u_star[i])
xyt_g=np.array(xyt_g)
u_g=np.array(u_g)

xyt_ib = np.vstack([xyt_t_negetive1, xyt_x_negetive4, xyt_x_positive4, xyt_y_negetive4, xyt_y_positive4])#(35750, 3)
u_ib = np.vstack([u_t_negetive1, u_x_negetive4, u_x_positive4, u_y_negetive4, u_y_positive4])#(35750, 1)

idx_ib = np.random.choice(xyt_ib.shape[0], 60,replace=False)
xyt_ib = xyt_ib[idx_ib,:]
u_ib = u_ib[idx_ib,:]

idx_g = np.random.choice(xyt_g.shape[0], 40,replace=False)
xyt_g = xyt_g[idx_g,:]
u_g = u_g[idx_g,:]

xyt_ibg=np.vstack([xyt_ib,xyt_g])
u_ibg=np.vstack([u_ib,u_g])


samples=lhs(3,5000)
x_c=samples[:,0:1]*8-4
y_c=samples[:,1:2]*8-4
t_c=samples[:,2:3]*2-1
xyt_c=np.hstack((x_c,y_c,t_c))

samples_net=lhs(3,10000)
x_net=samples_net[:,0:1]*8-4
y_net=samples_net[:,1:2]*8-4
t_net=samples_net[:,2:3]*2-1
xyt_net=np.hstack((x_net,y_net,t_net))
############################################################################
############################################################################
x_test=np.linspace(-4,4,65)
y_test=np.linspace(-4,4,65)
X_test_,Y_test_=np.meshgrid(x_test,y_test)
X_test=X_test_.flatten()[:,None]
Y_test=Y_test_.flatten()[:,None]
xy_test=np.hstack((X_test,Y_test))
t_test=np.zeros((4225,1),dtype=float)

xyt_test=np.hstack((xy_test,t_test))
xyt_test_tensor=torch.tensor(xyt_test,dtype=torch.float32).to(device)
############################################################################
#把所有的数据转换成tensor
############################################################################
xyt_ibg_tensor=torch.tensor(xyt_ibg,dtype=torch.float32).to(device)
u_ibg_tensor=torch.tensor(u_ibg,dtype=torch.float32).to(device)
# train_dataset=TensorDataset(xyt_bi_tensor,u_bi_tensor)
# train_loader=DataLoader(dataset=train_dataset,batch_size=512,shuffle=True)
xyt_c_tensor=torch.tensor(xyt_c,dtype=torch.float32,requires_grad=True).to(device)
xyt_net_tensor=torch.tensor(xyt_net,dtype=torch.float32,requires_grad=True).to(device)
############################################################################
#神经网络，十层，每层二十个神经元
############################################################################
class aspinns(nn.Module):
    def __init__(self,):
        super(aspinns,self).__init__()
        layers=[]
        layers.append(nn.Linear(3,20))
        layers.append(nn.Tanh())
        for _ in range(20):
            layers.append(nn.Linear(20,20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20,1))
        self.net=nn.Sequential(*layers)
        self._initialize_weights()
    def _initialize_weights(self):
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    def forward(self,x):
        return self.net(x)

class aspinns2(nn.Module):
    def __init__(self,):
        super(aspinns2,self).__init__()
        layers=[]
        layers.append(nn.Linear(3,20))
        layers.append(nn.Tanh())
        for _ in range(20):
            layers.append(nn.Linear(20,20))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(20,1))
        self.net=nn.Sequential(*layers)
        self._initialize_weights()
    def _initialize_weights(self):
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    def forward(self,x):
        return self.net(x)

aspinn=aspinns().to(device)
aspinn2=aspinns2().to(device)


# aspinn.load_state_dict(torch.load('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/aspinn2_weights.pt', weights_only=True))
mse=nn.MSELoss()
optimizer_adamw=torch.optim.AdamW(
    aspinn.parameters(),
    lr=0.001,
    weight_decay=0.01
)
optimizer_adamw2=torch.optim.AdamW(
    aspinn.parameters(),
    lr=0.0001,
    weight_decay=0.01
)
optimizer_lbfgs=torch.optim.LBFGS(
    aspinn.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=50,
    line_search_fn='strong_wolfe'
)
optimizer_lbfgs_aspinn2=torch.optim.LBFGS(
    aspinn2.parameters(),
    lr=1.0,
    max_iter=30000,
    max_eval=50000,  
    tolerance_grad=1e-9,  
    tolerance_change=torch.finfo(torch.float32).eps,  
    history_size=100,
    line_search_fn='strong_wolfe'
)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer=optimizer_adamw,
    mode='min',
    factor=0.95,
    patience=50,
    verbose=True,
    threshold=1e-4,
    min_lr=1e-5
)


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

    grad_du_dt = torch.autograd.grad(du_dt, collocation_points,
                                    grad_outputs=torch.ones_like(du_dt),
                                    create_graph=True, retain_graph=True)[0]
    d2u_dtdx = grad_du_dt[:, 0:1]  # d²u/dt dx
    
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
    grad_d3u_dx2dt = torch.autograd.grad(d3u_dx2dt,collocation_points,
                                        grad_outputs=torch.ones_like(d3u_dx2dt),
                                        create_graph=True, retain_graph=True)[0]
    d4u_dx2dtdx = grad_d3u_dx2dt[:, 0:1]
    
    # 构建残差项
    # 添加小常数防止数值不稳定
    epsilon = 1e-6
    res_ = d2u_dtdx + 2*d2u_dx2 - 6*du_dx*du_dx - 6 * u * d2u_dx2 - d4u_dx2dtdx + d2u_dy2 + epsilon
    res_mse_ = mse(res_, torch.zeros_like(res_))
    
    return res_, res_mse_

adamw_epoch1=500
adamw_epoch2=10000
lbfgs_epoch=100
epochs=200
"""
for epoch in range(adamw_epoch1):
    aspinn.train()
    optimizer_adamw.zero_grad()
    output=aspinn(xyt_ibg_tensor)
    res,res_mse=residual_f(xyt_c_tensor)
    loss_ibg=mse(output,u_ibg_tensor)
    loss=res_mse+loss_ibg
    loss.backward()
    optimizer_adamw.step()
    current_lr = optimizer_adamw.param_groups[0]['lr']
    print(f'Epoch [{epoch+1}/{adamw_epoch1}], Loss: {loss.item()},LR: {current_lr}')
"""

"""
MAX_GRAD_NORM=1.0
for epoch in range(adamw_epoch2):
    aspinn.train()
    optimizer_adamw.zero_grad()
    output=aspinn(xyt_ibg_tensor)
    res,res_mse=residual_f(xyt_c_tensor)
    loss_ibg=mse(output,u_ibg_tensor)
    loss=0.3*res_mse+0.7*loss_ibg
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        aspinn.parameters(),
        max_norm=MAX_GRAD_NORM,
        norm_type=2.0,
        error_if_nonfinite=False
    )
    optimizer_adamw.step()
    aspinn.eval()
    val_loss=0
    with torch.no_grad():
        u_pred_tensor=aspinn(xyt_test_tensor)
        u_exact=exact_init.flatten()[:, None]
        u_exact_tensor=torch.tensor(u_exact,dtype=torch.float32).to(device)
        val_loss+=mse(u_pred_tensor,u_exact_tensor).item()
    scheduler.step(val_loss)
    current_lr = optimizer_adamw.param_groups[0]['lr']
    print(f'AdamW Step {epoch+1}/{adamw_epoch2}, Loss: {loss.item()}, Val Loss: {val_loss}, LR: {current_lr}')
"""
"""
loss_list=[1,0]
state_list=[0]
for epoch in range(epochs):
    if loss_list[-1]==loss_list[-2]:
        prev_state = aspinn.state_dict().copy()
        for adamw_epoch in range(10):
            aspinn.train()
            optimizer_adamw2.zero_grad()
            output=aspinn(xyt_ibg_tensor)
            res,res_mse=residual_f(xyt_c_tensor)
            loss_ibg=mse(output,u_ibg_tensor)
            loss=res_mse+loss_ibg
            loss.backward()
            optimizer_adamw2.step()
            current_lr = optimizer_adamw2.param_groups[0]['lr']
            print(f'adamw Step {adamw_epoch+1}/{10}, Loss: {loss.item()},LR: {current_lr}')
        aspinn.load_state_dict(prev_state)
    aspinn.train()
    epoch_loss=0
    def closure():
        optimizer_lbfgs.zero_grad()
        output=aspinn(xyt_ibg_tensor)
        res,res_mse=residual_f(xyt_c_tensor)
        loss_ibg=mse(output,u_ibg_tensor)
        loss=res_mse+loss_ibg
        loss.backward()
        return loss
    loss = optimizer_lbfgs.step(closure)
    epoch_loss = loss.item() if loss is not None else 0
    print(f"L-BFGS Step {epoch+1}/{epochs} | Loss: {epoch_loss}")
    if torch.isnan(torch.tensor(epoch_loss)):
        prev_state = state_list[0]
        aspinn.load_state_dict(prev_state)
        for adamw_epoch in range(10):
            aspinn.train()
            optimizer_adamw2.zero_grad()
            output=aspinn(xyt_ibg_tensor)
            res,res_mse=residual_f(xyt_c_tensor)
            loss_ibg=mse(output,u_ibg_tensor)
            loss=res_mse+loss_ibg
            loss.backward()
            optimizer_adamw2.step()
            current_lr = optimizer_adamw2.param_groups[0]['lr']
            print(f'adamw Step {adamw_epoch+1}/{10}, Loss: {loss.item()},LR: {current_lr}')
        aspinn.load_state_dict(prev_state)
        continue
    loss_list.append(epoch_loss)
    current_state=aspinn.state_dict().copy()
    state_list[0]=current_state
"""


"""
for epoch in range(lbfgs_epoch):
    aspinn.train()
    epoch_loss=0
    def closure():
        optimizer_lbfgs.zero_grad()
        output=aspinn(xyt_ibg_tensor)
        res,res_mse=residual_f(xyt_c_tensor)
        loss_ibg=mse(output,u_ibg_tensor)
        loss=res_mse+loss_ibg
        loss.backward()
        return loss
    loss = optimizer_lbfgs.step(closure)
    epoch_loss = loss.item() if loss is not None else 0
    print(f"L-BFGS Step {epoch+1}/{lbfgs_epoch} | Loss: {epoch_loss}")
"""


iteration = 0
prev_iter = -1
prev_loss = None

aspinn.train()
def closure():
    global iteration, prev_iter
    optimizer_lbfgs.zero_grad()
    output=aspinn(xyt_ibg_tensor)
    res,res_mse=residual_f(xyt_c_tensor)
    loss_ibg=mse(output,u_ibg_tensor)
    loss=res_mse+loss_ibg
    loss.backward()
    # 获取当前内部迭代次数
    current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
    # 只有当迭代次数变化时才打印
    if current_iter != prev_iter:
        prev_iter = current_iter
        iteration += 1
        print(f"Iteration {iteration}: Loss = {loss.item():.8f}")
    return loss

# 运行优化
print("Starting L-BFGS optimization...")
final_loss = optimizer_lbfgs.step(closure)
print("\nOptimization finished!")
print(f"Final loss: {final_loss.item():.8f}")
print(f"Total internal iterations: {iteration}")

#####################################################################
# 第二阶段
#####################################################################
iteration2 = 0
prev_iter2 = -1
prev_loss2 = None
aspinn2.train()
def closure2():
    global iteration2, prev_iter2, prev_loss2
    optimizer_lbfgs_aspinn2.zero_grad()
    output = aspinn2(xyt_ibg_tensor)
    res, res_mse = residual_f(xyt_c_tensor)
    loss_ibg = mse(output, u_ibg_tensor)
    tepo=aspinn2(xyt_net_tensor)-aspinn(xyt_net_tensor)
    loss_net=mse(tepo,torch.zeros_like(tepo))
    loss = res_mse + loss_ibg+loss_net
    loss.backward()
    # 计算当前所有参数的梯度范数
    total_norm = 0.0
    for p in aspinn2.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    # 获取当前内部迭代次数
    current_iter = optimizer_lbfgs_aspinn2.state_dict()['state'][0].get('n_iter', 0)
    # 计算损失变化
    loss_delta = None
    if prev_loss2 is not None:
        loss_delta = abs(loss.item() - prev_loss2)
    prev_loss2 = loss.item()
    # 只有当迭代次数变化时才打印
    if current_iter != prev_iter2:
        prev_iter2 = current_iter
        iteration2 += 1
        print(f"Stage2 Iteration {iteration2}: Loss = {loss.item():.8f}, Grad Norm = {total_norm:.2e}, Loss Delta = {loss_delta if loss_delta is not None else 'N/A'}")
    return loss
# 运行优化
print("Starting L-BFGS optimization...")
final_loss = optimizer_lbfgs_aspinn2.step(closure2)
print("\nOptimization finished!")
print(f"Final loss: {final_loss.item():.8f}")
print(f"Total internal iterations: {iteration2}")

torch.save(aspinn.state_dict(), 'W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/1/aspinn_two_stage_resnet_weights.pth')
aspinn.eval()

u_pred_tensor=aspinn(xyt_test_tensor)
u_pred=u_pred_tensor.detach().cpu().numpy().reshape(65,65)

fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=[15,5])

a1=ax1.pcolormesh(A,B,exact_init,shading='auto',cmap='gist_rainbow')
fig.colorbar(a1,ax=ax1)

a2=ax2.pcolormesh(A,B,u_pred,shading='auto',cmap='gist_rainbow')
fig.colorbar(a2,ax=ax2)

a3=ax3.pcolormesh(A,B,exact_init-u_pred,shading='auto',cmap='gist_rainbow')
fig.colorbar(a3,ax=ax3)

plt.show()

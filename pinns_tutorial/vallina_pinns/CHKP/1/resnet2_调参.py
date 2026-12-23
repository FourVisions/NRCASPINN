import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset,DataLoader
from pyDOE import lhs
import os


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.init()  # 显式初始化 CUDA 上下文

def random_seeder(np_seed, torch_seed, torch_cuda_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_cuda_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
    if (-1<xyt_star[i][0]<1) and (-1<xyt_star[i][1]<1): # (xyt_star[i][2]!=0):#去除t=0的点
        xyt_g.append(xyt_star[i])
        u_g.append(u_star[i])
xyt_g=np.array(xyt_g)
u_g=np.array(u_g)

xyt_ib = np.vstack([xyt_t_negetive1, xyt_x_negetive4, xyt_x_positive4, xyt_y_negetive4, xyt_y_positive4])#(35750, 3)
u_ib = np.vstack([u_t_negetive1, u_x_negetive4, u_x_positive4, u_y_negetive4, u_y_positive4])#(35750, 1)

x_test=np.linspace(-4,4,65)
y_test=np.linspace(-4,4,65)
X_test_,Y_test_=np.meshgrid(x_test,y_test)
X_test=X_test_.flatten()[:,None]
Y_test=Y_test_.flatten()[:,None]
xy_test=np.hstack((X_test,Y_test))
t_test=np.zeros((4225,1),dtype=float)
xyt_test=np.hstack((xy_test,t_test))
xyt_test_tensor=torch.tensor(xyt_test,dtype=torch.float32).to(device)




script_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(script_dir, 'fig2_resnet2')
os.makedirs(fig_dir, exist_ok=True)
print(f"图像将保存到目录: {fig_dir}")
for seed in range(10000):
    random_seeder(seed,seed,seed)
    idx_ib = np.random.choice(xyt_ib.shape[0],500,replace=False)
    xyt_ib = xyt_ib[idx_ib,:]
    u_ib = u_ib[idx_ib,:]

    idx_g = np.random.choice(xyt_g.shape[0], 500,replace=False)
    xyt_g = xyt_g[idx_g,:]
    u_g = u_g[idx_g,:]

    xyt_ibg=np.vstack([xyt_ib,xyt_g])
    u_ibg=np.vstack([u_ib,u_g])

    samples=lhs(3,10000)
    x_c=samples[:,0:1]*8-4
    y_c=samples[:,1:2]*8-4
    t_c=samples[:,2:3]*2-1
    xyt_c=np.hstack((x_c,y_c,t_c))

    xyt_ibg_tensor=torch.tensor(xyt_ibg,dtype=torch.float32).to(device)
    u_ibg_tensor=torch.tensor(u_ibg,dtype=torch.float32).to(device)
    # train_dataset=TensorDataset(xyt_bi_tensor,u_bi_tensor)
    # train_loader=DataLoader(dataset=train_dataset,batch_size=512,shuffle=True)
    xyt_c_tensor=torch.tensor(xyt_c,dtype=torch.float32,requires_grad=True).to(device)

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
    class aspinns(nn.Module):
        def __init__(self,):
            super(aspinns,self).__init__()
            self.input=nn.Linear(3,20)
            self.tanh=nn.Tanh()
            self.output=nn.Linear(20,1)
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

    aspinn=aspinns().to(device)
    # aspinn.load_state_dict(torch.load('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/1/aspinn_resnet2_weights.pth', weights_only=True))
    mse=nn.MSELoss()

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


    iteration = 0
    prev_iter = -1
    aspinn.train()
    nan_detected = False
    
    def closure():
        global iteration, prev_iter, nan_detected
        optimizer_lbfgs.zero_grad()
        output=aspinn(xyt_ibg_tensor)
        res,res_mse=residual_f(xyt_c_tensor)
        loss_ibg=mse(output,u_ibg_tensor)
        loss=res_mse+loss_ibg
        
        # 检查损失是否为NaN
        if torch.isnan(loss):
            nan_detected = True
            print(f"Seed{seed}: NaN detected in loss, stopping optimization")
            return loss
            
        loss.backward()
        # 获取当前内部迭代次数
        current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
        # 只有当迭代次数变化时才打印
        if current_iter != prev_iter:
            prev_iter = current_iter
            iteration += 1
            print(f"Seed{seed} Iteration {iteration}: Loss = {loss.item():.8f}")
        return loss
    
    print("Starting L-BFGS optimization...")
    try:
        final_loss = optimizer_lbfgs.step(closure)
        if nan_detected:
            print(f"Seed{seed}: Optimization stopped due to NaN loss")
        else:
            print("\nOptimization finished!")
            print(f"Final loss: {final_loss.item():.8f}")
            print(f"Total internal iterations: {iteration}")
    except Exception as e:
        print(f"Seed{seed}: Optimization error: {e}")
        nan_detected = True
    #"""

    # torch.save(aspinn.state_dict(), 'W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/aspinn_resnet2_weights.pth')
    aspinn.eval()

    u_pred_tensor=aspinn(xyt_test_tensor)
    u_pred=u_pred_tensor.detach().cpu().numpy().reshape(65,65)

    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=[15,5])

    a1=ax1.pcolormesh(A,B,exact_init,shading='auto',cmap='gist_rainbow')
    fig.colorbar(a1,ax=ax1)

    a2=ax2.pcolormesh(A,B,u_pred,shading='auto',cmap='gist_rainbow')
    fig.colorbar(a2,ax=ax2)

    a3=ax3.pcolormesh(A,B,np.abs(exact_init-u_pred),shading='auto',cmap='gist_rainbow')
    fig.colorbar(a3,ax=ax3)

    # 在图片标题中标注是否出现NaN
    if nan_detected:
        fig.suptitle(f'Seed {seed} - NaN detected during optimization', fontsize=14)
    else:
        fig.suptitle(f'Seed {seed} - Normal optimization', fontsize=14)

    save_path = os.path.join(fig_dir, f'seed{seed}.png')
    plt.savefig(save_path)
    print(f"图像已保存: {save_path}")
    plt.close()

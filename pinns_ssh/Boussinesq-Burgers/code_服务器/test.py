import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pyDOE import lhs
import sys

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def random_seeder(np_seed, torch_seed, torch_cuda_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_cuda_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

data_u=scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/Boussinesq-Burgers/data/data_u.mat')
data_v=scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/Boussinesq-Burgers/data/data_v.mat')

for seed in range(100):
    random_seeder(seed, seed, seed)

    u=data_u['u']
    v=data_v['v']

    t=data_v['tt']
    x=data_v['xx']
    T,X=np.meshgrid(t,x)

    # initial points
    t_i=T[:,0:1]
    x_i=X[:,0:1]
    tx_i=np.hstack((t_i,x_i))
    u_i=u[:,0:1]
    v_i=v[:,0:1]
    v_i_sum=np.sum(v_i)
    #boundary points
    t_b_u=T[0:1,:].reshape(-1,1)
    x_b_u=X[0:1,:].reshape(-1,1)
    tx_b_u=np.hstack((t_b_u,x_b_u))
    u_b_u=u[0:1,:].reshape(-1,1)
    v_b_u=v[0:1,:].reshape(-1,1)

    t_b_l=T[1024:1025,:].reshape(-1,1)
    x_b_l=X[1024:1025,:].reshape(-1,1)
    tx_b_l=np.hstack((t_b_l,x_b_l))
    u_b_l=u[1024:1025,:].reshape(-1,1)
    v_b_l=v[1024:1025,:].reshape(-1,1)

    tx_b=np.vstack((tx_b_u,tx_b_l))
    u_b=np.vstack((u_b_u,u_b_l))
    v_b=np.vstack((v_b_u,v_b_l))

    #边界和初始分别随机抽取
    idx_i = np.random.choice(tx_i.shape[0], 30, replace=False)
    tx_i = tx_i[idx_i,:]
    u_i = u_i[idx_i,:]
    v_i = v_i[idx_i,:]

    idx_b = np.random.choice(tx_b.shape[0], 70, replace=False)
    tx_b = tx_b[idx_b,:]
    u_b = u_b[idx_b,:]
    v_b = v_b[idx_b,:]

    #初边值
    tx_ib=np.vstack((tx_i,tx_b))
    u_ib=np.vstack((u_i,u_b))
    v_ib=np.vstack((v_i,v_b))

    #内部点
    samples=lhs(2,10000)
    t_f=samples[:,0:1]*4-2
    x_f=samples[:,1:2]*40-20
    tx_f=np.hstack((t_f,x_f))

    #变成tensor
    tx_ib_tensor = torch.tensor(tx_ib, dtype=torch.float).to(device)
    u_ib_tensor = torch.tensor(u_ib, dtype=torch.float).to(device)
    v_ib_tensor = torch.tensor(v_ib, dtype=torch.float).to(device)

    tx_f_tensor=torch.tensor(tx_f,dtype=torch.float,requires_grad=True).to(device)

    class PINN(nn.Module):
        def __init__(self, ):
            super(PINN, self).__init__()
            self.input = nn.Linear(2, 40)
            self.tanh = nn.Tanh()
            self.output = nn.Linear(40, 2)
            self.block = nn.ModuleList([nn.Linear(40, 40) for _ in range(6)])
            nn.init.xavier_uniform_(self.input.weight)
            nn.init.zeros_(self.input.bias)
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)
            for i in range(6):
                nn.init.xavier_uniform_(self.block[i].weight)
                nn.init.zeros_(self.block[i].bias)

        def forward(self, tx):
            tx = self.tanh(self.input(tx))
            for i in range(6):
                tx = self.tanh(self.block[i](tx))
            out = self.output(tx)
            return out
        
    pinn = PINN().to(device)
    optimizer_adam = torch.optim.AdamW(
        pinn.parameters(),
        lr=0.001,
        weight_decay=0.01
    )
    optimizer_lbfgs = torch.optim.LBFGS(
        pinn.parameters(),
        lr=1.0,
        max_iter=30000,
        max_eval=50000,
        tolerance_grad=1e-9,
        tolerance_change=torch.finfo(torch.float32).eps,
        history_size=100,
        line_search_fn='strong_wolfe'
    )
    mse = nn.MSELoss()

    def residual_f(points, net):
        out = net(points)
        u = out[:, 0:1] 
        v = out[:, 1:2] 
        grad_u = torch.autograd.grad(
            u,
            points,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]
        du_dt = grad_u[:, 0:1]
        du_dx = grad_u[:, 1:2]
        grad_v = torch.autograd.grad(
            v,
            points,
            grad_outputs=torch.ones_like(v),
            create_graph=True,
            retain_graph=True
        )[0]
        dv_dt = grad_v[:, 0:1]
        dv_dx = grad_v[:, 1:2]
        # 二阶导数
        grad_du_dx = torch.autograd.grad(
            du_dx,
            points,
            grad_outputs=torch.ones_like(du_dx),
            create_graph=True,
            retain_graph=True
        )[0]
        du_dxdx = grad_du_dx[:, 1:2]
        # 三阶导数
        grad_du_dxdx = torch.autograd.grad(
            du_dxdx,
            points,
            grad_outputs=torch.ones_like(du_dxdx),
            create_graph=True,
            retain_graph=True
        )[0]
        du_dxdxdx = grad_du_dxdx[:, 1:2]
        # 计算方程的损失
        eq1 = du_dt+2*u*du_dx-0.5*dv_dx
        eq2 = dv_dt+2*(du_dx*v+dv_dx*u)-0.5*du_dxdxdx
        res1 = mse(eq1, torch.zeros_like(eq1))
        res2 = mse(eq2, torch.zeros_like(eq2))
        return res1 + res2

    iteration = 0
    prev_iter = -1
    pinn.train()
    def closure():
        global iteration, prev_iter
        optimizer_lbfgs.zero_grad()
        output_ib = pinn(tx_ib_tensor)
        loss_ib = mse(output_ib[:, 0:1], u_ib_tensor) + mse(output_ib[:, 1:2], v_ib_tensor)
        loss_f = residual_f(tx_f_tensor, pinn)
        t_list = np.random.uniform(-2,2,20)
        loss_m=0
        for tepo in t_list:
            t_m=tepo*np.ones_like(x_i)
            tx_m=np.hstack((t_m,x_i))
            tx_m_tensor = torch.tensor(tx_m, dtype=torch.float).to(device)
            v_m=pinn(tx_m_tensor)[:, 1:2].cpu().detach().numpy()
            v_m_sum=np.sum(v_m)
            loss_m=loss_m+abs(v_m_sum-v_i_sum)
        loss_m=loss_m/512
        loss = loss_f + loss_ib+loss_m
        loss.backward()
        # 获取当前内部迭代次数
        current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
        # 只有当迭代次数变化时才打印
        if current_iter != prev_iter:
            prev_iter = current_iter
            iteration += 1
            print(f"Iteration {iteration}: Loss = {loss.item():.8f}")
        return loss

    print("Starting L-BFGS optimization")
    final_loss = optimizer_lbfgs.step(closure)
    print("\nOptimization finished!")
    print(f"Final loss: {final_loss.item():.8f}")
    print(f"Total internal iterations: {iteration}")

    pinn.eval()
    tx=np.hstack((T.flatten()[:,None],X.flatten()[:,None]))
    tx_tensor=torch.tensor(tx,dtype=torch.float).to(device)
    with torch.no_grad():
        output=pinn(tx_tensor)
        u_pred=output[:,0:1].cpu().numpy().reshape(-1,201)
        v_pred=output[:,1:2].cpu().numpy().reshape(-1,201)

    fig, axes = plt.subplots(2, 3, figsize=[15,7])
    ax11, ax12, ax13 = axes[0]
    ax21, ax22, ax23 = axes[1]

    a11 = ax11.pcolormesh(T, X, u, shading='auto', cmap='jet')
    ax11.set_title('Exact u')
    ax11.set_ylabel('x',fontsize=15)
    ax11.set_xlim(-2,2)
    ax11.set_ylim(-20,20)
    fig.colorbar(a11, ax=ax11)

    a12 = ax12.pcolormesh(T, X, u_pred, shading='auto', cmap='jet')
    ax12.set_title('Predicted u')
    ax12.set_xlim(-2,2)
    ax12.set_ylim(-20,20)
    fig.colorbar(a12, ax=ax12)

    a13 = ax13.pcolormesh(T, X, abs(u-u_pred), shading='auto', cmap='jet')
    ax13.set_title('Absolute Error')
    ax13.set_xlim(-2,2)
    ax13.set_ylim(-20,20)
    fig.colorbar(a13, ax=ax13)

    a21 = ax21.pcolormesh(T, X, v, shading='auto', cmap='jet')
    ax21.set_title('Exact v')
    ax21.set_xlabel('t',fontsize=15)
    ax21.set_ylabel('x',fontsize=15)
    ax21.set_xlim(-2,2)
    ax21.set_ylim(-20,20)
    fig.colorbar(a21, ax=ax21)

    a22 = ax22.pcolormesh(T, X, v_pred, shading='auto', cmap='jet')
    ax22.set_title('Predicted v')
    ax22.set_xlabel('t',fontsize=15)
    ax22.set_xlim(-2,2)
    ax22.set_ylim(-20,20)
    fig.colorbar(a22, ax=ax22)

    a23 = ax23.pcolormesh(T, X, abs(v - v_pred), shading='auto', cmap='jet')
    ax23.set_title('Absolute Error')
    ax23.set_xlabel('t',fontsize=15)
    ax23.set_xlim(-2,2)
    ax23.set_ylim(-20,20)
    fig.colorbar(a23, ax=ax23)
    # plt.show()
    plt.savefig(f'/home/anhl002/dev/python/pinns_pytorch/Boussinesq-Burgers/fig/{seed}.png')
    plt.close()
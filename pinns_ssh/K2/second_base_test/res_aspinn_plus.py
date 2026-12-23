import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pyDOE import lhs
import sys

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

def random_seeder(np_seed, torch_seed, torch_cuda_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_cuda_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

data_q=scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/K2/second_base/second_q.mat')
data_v=scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/K2/second_base/second_v.mat')

for seed in range(30):
    random_seeder(seed, seed, seed)
    q=data_q['q2']
    q_real=np.real(q)
    q_imag=np.imag(q)
    q_module=np.sqrt(q_real**2+q_imag**2)
    v=data_v['v2']

    t=data_v['tt']
    x=data_v['xx']
    T,X=np.meshgrid(t,x)
    #初值
    t_i = T[:, 0:1]
    x_i = X[:, 0:1]
    tx_i = np.hstack((t_i, x_i))
    q_real_i = q_real[:, 0:1]
    q_imag_i = q_imag[:, 0:1]
    v_i = v[:, 0:1]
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

    #初边值
    tx_ib=np.vstack((tx_i,tx_b))
    q_real_ib=np.vstack((q_real_i,q_real_b))
    q_imag_ib=np.vstack((q_imag_i,q_imag_b))
    v_ib=np.vstack((v_i,v_b))
    #随机抽取
    idx_ib=np.random.choice(tx_ib.shape[0], 500, replace=False)
    tx_ib=tx_ib[idx_ib,:]
    q_real_ib=q_real_ib[idx_ib,:]
    q_imag_ib=q_imag_ib[idx_ib,:]
    v_ib=v_ib[idx_ib,:]
    #梯度点
    t_g1 = T[30:90, 360:440].reshape(-1, 1)
    x_g1 = X[30:90, 360:440].reshape(-1, 1)
    tx_g1 = np.hstack((t_g1, x_g1))
    q_real_g1 = q_real[30:90, 360:440].reshape(-1, 1)
    q_imag_g1 = q_imag[30:90, 360:440].reshape(-1, 1)
    v_g1 = v[30:90, 360:440].reshape(-1, 1)

    t_g2 = T[195:220, 260:540].reshape(-1, 1)
    x_g2 = X[195:220, 260:540].reshape(-1, 1)
    tx_g2 = np.hstack((t_g2, x_g2))
    q_real_g2 = q_real[195:220, 260:540].reshape(-1, 1)
    q_imag_g2 = q_imag[195:220, 260:540].reshape(-1, 1)
    v_g2 = v[195:220, 260:540].reshape(-1, 1)

    t_g3 = T[250:270, 180:620].reshape(-1, 1)
    x_g3 = X[250:270, 180:620].reshape(-1, 1)
    tx_g3 = np.hstack((t_g3, x_g3))
    q_real_g3 = q_real[250:270, 180:620].reshape(-1, 1)
    q_imag_g3 = q_imag[250:270, 180:620].reshape(-1, 1)
    v_g3 = v[250:270, 180:620].reshape(-1, 1)

    t_g4 = T[310:340, 260:540].reshape(-1, 1)
    x_g4 = X[310:340, 260:540].reshape(-1, 1)
    tx_g4 = np.hstack((t_g4, x_g4))
    q_real_g4 = q_real[310:340, 260:540].reshape(-1, 1)
    q_imag_g4 = q_imag[310:340, 260:540].reshape(-1, 1)
    v_g4 = v[310:340, 260:540].reshape(-1, 1)

    t_g5 = T[380:480, 370:430].reshape(-1, 1)
    x_g5 = X[380:480, 370:430].reshape(-1, 1)
    tx_g5 = np.hstack((t_g5, x_g5))
    q_real_g5 = q_real[380:480, 370:430].reshape(-1, 1)
    q_imag_g5 = q_imag[380:480, 370:430].reshape(-1, 1)
    v_g5 = v[380:480, 370:430].reshape(-1, 1)

    idx_g1 = np.random.choice(tx_g1.shape[0], 20, replace=False)
    tx_g1 = tx_g1[idx_g1, :]
    q_real_g1 = q_real_g1[idx_g1, :]
    q_imag_g1 = q_imag_g1[idx_g1, :]
    v_g1 = v_g1[idx_g1, :]

    idx_g2 = np.random.choice(tx_g2.shape[0], 20, replace=False)
    tx_g2 = tx_g2[idx_g2, :]
    q_real_g2 = q_real_g2[idx_g2, :]
    q_imag_g2 = q_imag_g2[idx_g2, :]
    v_g2 = v_g2[idx_g2, :]

    idx_g3 = np.random.choice(tx_g3.shape[0], 60, replace=False)
    tx_g3 = tx_g3[idx_g3, :]
    q_real_g3 = q_real_g3[idx_g3, :]
    q_imag_g3 = q_imag_g3[idx_g3, :]
    v_g3 = v_g3[idx_g3, :]

    idx_g4 = np.random.choice(tx_g4.shape[0], 20, replace=False)
    tx_g4 = tx_g4[idx_g4, :]
    q_real_g4 = q_real_g4[idx_g4, :]
    q_imag_g4 = q_imag_g4[idx_g4, :]
    v_g4 = v_g4[idx_g4, :]

    idx_g5 = np.random.choice(tx_g5.shape[0], 20, replace=False)
    tx_g5 = tx_g5[idx_g5, :]
    q_real_g5 = q_real_g5[idx_g5, :]
    q_imag_g5 = q_imag_g5[idx_g5, :]
    v_g5 = v_g5[idx_g5, :]

    tx_g = np.vstack((tx_g1, tx_g2, tx_g3, tx_g4, tx_g5))
    q_real_g = np.vstack((q_real_g1, q_real_g2, q_real_g3, q_real_g4, q_real_g5))
    q_imag_g = np.vstack((q_imag_g1, q_imag_g2, q_imag_g3, q_imag_g4, q_imag_g5))
    v_g = np.vstack((v_g1, v_g2, v_g3, v_g4, v_g5))

    #内部点
    samples=lhs(2,60000)
    t_f=samples[:,0:1]*8-4
    x_f=samples[:,1:2]*6-3
    tx_f=np.hstack((t_f,x_f))

    tx_ibg=np.vstack((tx_ib,tx_g))
    q_real_ibg=np.vstack((q_real_ib,q_real_g))
    q_imag_ibg=np.vstack((q_imag_ib,q_imag_g))
    v_ibg=np.vstack((v_ib,v_g))

    tx_ibg_tensor=torch.tensor(tx_ibg,dtype=torch.float).to(device)
    q_real_ibg_tensor=torch.tensor(q_real_ibg,dtype=torch.float).to(device)
    q_imag_ibg_tensor=torch.tensor(q_imag_ibg,dtype=torch.float).to(device)
    v_ibg_tensor=torch.tensor(v_ibg,dtype=torch.float).to(device)
    tx_f_tensor=torch.tensor(tx_f,dtype=torch.float,requires_grad=True).to(device)

    class ResBlock(nn.Module):
        def __init__(self):
            super(ResBlock, self).__init__()
            self.fc1 = nn.Linear(80, 80)
            self.fc2 = nn.Linear(80, 80)
            self.tanh = nn.Tanh()
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.zeros_(self.fc1.bias)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x):
            x0=x
            x1 = self.tanh(self.fc1(x))
            x2 = self.fc2(x1)
            x3 = self.tanh(x2*x0+x0)
            return x3

    class PINN(nn.Module):
        def __init__(self, ):
            super(PINN, self).__init__()
            self.input = nn.Linear(2, 80)
            self.tanh = nn.Tanh()
            self.output = nn.Linear(80, 3)
            self.block = nn.ModuleList([ResBlock() for _ in range(6)])
            nn.init.xavier_uniform_(self.input.weight)
            nn.init.zeros_(self.input.bias)
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, x):
            x = self.tanh(self.input(x))
            for i in range(6):
                x = self.block[i](x)
            out = self.output(x)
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
        a = out[:, 0:1]  # real
        b = out[:, 1:2]  # image
        v = out[:, 2:3]  #
        # 一阶导数
        grad_a = torch.autograd.grad(
            a,
            points,
            grad_outputs=torch.ones_like(a),
            create_graph=True,
            retain_graph=True
        )[0]
        da_dt = grad_a[:, 0:1]
        da_dx = grad_a[:, 1:2]
        grad_b = torch.autograd.grad(
            b,
            points,
            grad_outputs=torch.ones_like(b),
            create_graph=True,
            retain_graph=True
        )[0]
        db_dt = grad_b[:, 0:1]
        db_dx = grad_b[:, 1:2]
        grad_v = torch.autograd.grad(
            v,
            points,
            grad_outputs=torch.ones_like(v),
            create_graph=True,
            retain_graph=True
        )[0]
        dv_dx = grad_v[:, 1:2]
        # 二阶导数
        grad_db_dx = torch.autograd.grad(
            db_dx,
            points,
            grad_outputs=torch.ones_like(db_dx),
            create_graph=True,
            retain_graph=True
        )[0]
        db_dxdt = grad_db_dx[:, 0:1]
        grad_da_dx = torch.autograd.grad(
            da_dx,
            points,
            grad_outputs=torch.ones_like(da_dx),
            create_graph=True,
            retain_graph=True
        )[0]
        da_dxdt = grad_da_dx[:, 0:1]
        # 计算方程的损失
        eq_q1 = da_dt - db_dxdt - v * b
        eq_q2 = db_dt + da_dxdt + v * a
        eq_v = dv_dx - 4 * (a * da_dt + b * db_dt)
        res_q1 = mse(eq_q1, torch.zeros_like(eq_q1))
        res_q2 = mse(eq_q2, torch.zeros_like(eq_q2))
        res_v = mse(eq_v, torch.zeros_like(eq_v))
        return res_q1 + res_q2 + res_v

    iteration = 0
    prev_iter = -1
    pinn.train()
    def closure():
        global iteration, prev_iter
        optimizer_lbfgs.zero_grad()
        output_ibg = pinn(tx_ibg_tensor)
        loss_ibg = mse(output_ibg[:, 0:1], q_real_ibg_tensor) + mse(output_ibg[:, 1:2], q_imag_ibg_tensor) + mse(output_ibg[:, 2:3], v_ibg_tensor)
        loss_c = residual_f(tx_f_tensor, pinn)
        loss = loss_c + loss_ibg
        loss.backward()
        # 获取当前内部迭代次数
        current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
        # 只有当迭代次数变化时才打印
        if current_iter != prev_iter:
            prev_iter = current_iter
            iteration += 1
            print(f"seed: {seed} Iteration {iteration}: Loss = {loss.item():.8f}")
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
        q_real_pred=output[:,0:1].cpu().numpy()
        q_imag_pred=output[:,1:2].cpu().numpy()
        v_pred=output[:,2:3].cpu().numpy().reshape(-1,801)
        q_module_pred=np.sqrt(q_real_pred**2+q_imag_pred**2).reshape(-1,801)
    fig, axes = plt.subplots(2, 3, figsize=[15, 5])
    ax11, ax12, ax13 = axes[0]
    ax21, ax22, ax23 = axes[1]
    a11 = ax11.pcolormesh(T, X, q_module, shading='auto', cmap='gist_rainbow')
    ax11.set_title('Exact')
    ax11.scatter(tx_ibg[:,0], tx_ibg[:,1], color='black', s=2, marker='.')
    fig.colorbar(a11, ax=ax11)
    a12 = ax12.pcolormesh(T, X, q_module_pred, shading='auto', cmap='gist_rainbow')
    ax12.set_title('Predicted')
    fig.colorbar(a12, ax=ax12)
    a13 = ax13.pcolormesh(T, X, abs(q_module - q_module_pred), shading='auto', cmap='gist_rainbow')
    ax13.set_title('Error')
    fig.colorbar(a13, ax=ax13)

    a21 = ax21.pcolormesh(T, X, v, shading='auto', cmap='gist_rainbow')
    fig.colorbar(a21, ax=ax21)
    a22 = ax22.pcolormesh(T, X, v_pred, shading='auto', cmap='gist_rainbow')
    fig.colorbar(a22, ax=ax22)
    a23 = ax23.pcolormesh(T, X, abs(v - v_pred), shading='auto', cmap='gist_rainbow')
    fig.colorbar(a23, ax=ax23)
    plt.suptitle(f'nrl-ASPINN(seed{seed})')
    plt.savefig(f'second_nrl_aspinn_seed{seed}.png')
    plt.close()



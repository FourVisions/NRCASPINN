import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pyDOE import lhs
import time
import sys

device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

def random_seeder(np_seed, torch_seed, torch_cuda_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_cuda_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

data_q = scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/K2/new1/first_q.mat')
data_v = scipy.io.loadmat('/home/anhl002/dev/python/pinns_pytorch/K2/new1/first_v.mat')

for seed in range(50):
    if seed!=0:
        continue
    start_time=time.time()
    random_seeder(seed, seed, seed)

    q = data_q['q']
    q_real = np.real(q)
    q_imag = np.imag(q)
    q_module = np.sqrt(q_real ** 2 + q_imag ** 2)
    v = data_v['v']

    t = data_v['tt']
    x = data_v['xx']
    T, X = np.meshgrid(t, x)

    # 初值
    t_i = T[:, 0:1]
    x_i = X[:, 0:1]
    tx_i = np.hstack((t_i, x_i))
    q_real_i = q_real[:, 0:1]
    q_imag_i = q_imag[:, 0:1]
    v_i = v[:, 0:1]

    # 边值
    t_b_u = T[0:1, :].reshape(-1, 1)
    x_b_u = X[0:1, :].reshape(-1, 1)
    tx_b_u = np.hstack((t_b_u, x_b_u))
    q_real_b_u = q_real[0:1, :].reshape(-1, 1)
    q_imag_b_u = q_imag[0:1, :].reshape(-1, 1)
    v_b_u = v[0:1, :].reshape(-1, 1)

    t_b_l = T[600:601, :].reshape(-1, 1)
    x_b_l = X[600:601, :].reshape(-1, 1)
    tx_b_l = np.hstack((t_b_l, x_b_l))
    q_real_b_l = q_real[600:601, :].reshape(-1, 1)
    q_imag_b_l = q_imag[600:601, :].reshape(-1, 1)
    v_b_l = v[600:601, :].reshape(-1, 1)

    tx_b = np.vstack((tx_b_u, tx_b_l))
    q_real_b = np.vstack((q_real_b_u, q_real_b_l))
    q_imag_b = np.vstack((q_imag_b_u, q_imag_b_l))
    v_b = np.vstack((v_b_u, v_b_l))

    # 边界和初始分别随机抽取
    idx_i = np.random.choice(tx_i.shape[0], 70, replace=False)
    tx_i = tx_i[idx_i, :]
    q_real_i = q_real_i[idx_i, :]
    q_imag_i = q_imag_i[idx_i, :]
    v_i = v_i[idx_i, :]

    idx_b = np.random.choice(tx_b.shape[0], 100, replace=False)
    tx_b = tx_b[idx_b, :]
    q_real_b = q_real_b[idx_b, :]
    q_imag_b = q_imag_b[idx_b, :]
    v_b = v_b[idx_b, :]

    # 内部点
    samples = lhs(2, 100)
    t_f = samples[:, 0:1] * 6 - 3
    x_f = samples[:, 1:2] * 6 - 3
    tx_f = np.hstack((t_f, x_f))
    # 变成tensor
    tx_i_tensor = torch.tensor(tx_i, dtype=torch.float).to(device)
    q_real_i_tensor = torch.tensor(q_real_i, dtype=torch.float).to(device)
    q_imag_i_tensor = torch.tensor(q_imag_i, dtype=torch.float).to(device)
    v_i_tensor = torch.tensor(v_i, dtype=torch.float).to(device)

    tx_b_tensor = torch.tensor(tx_b, dtype=torch.float).to(device)
    q_real_b_tensor = torch.tensor(q_real_b, dtype=torch.float).to(device)
    q_imag_b_tensor = torch.tensor(q_imag_b, dtype=torch.float).to(device)
    v_b_tensor = torch.tensor(v_b, dtype=torch.float).to(device)

    tx_f_tensor = torch.tensor(tx_f, dtype=torch.float, requires_grad=True).to(device)


    class PINN(nn.Module):
        def __init__(self, ):
            super(PINN, self).__init__()
            self.input = nn.Linear(2, 100)
            self.tanh = nn.Tanh()
            self.output = nn.Linear(100, 3)
            self.block = nn.ModuleList([nn.Linear(100, 100) for _ in range(6)])
            nn.init.xavier_uniform_(self.input.weight)
            nn.init.zeros_(self.input.bias)
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)
            for i in range(6):
                nn.init.xavier_uniform_(self.block[i].weight)
                nn.init.zeros_(self.block[i].bias)

        def forward(self, x):
            x = self.tanh(self.input(x))
            for i in range(6):
                x = self.tanh(self.block[i](x))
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
        output_i = pinn(tx_i_tensor)
        loss_i = mse(output_i[:, 0:1], q_real_i_tensor) + mse(output_i[:, 1:2], q_imag_i_tensor) + mse(output_i[:, 2:3],
                                                                                                       v_i_tensor)
        output_b = pinn(tx_b_tensor)
        loss_b = mse(output_b[:, 0:1], q_real_b_tensor) + mse(output_b[:, 1:2], q_imag_b_tensor) + mse(output_b[:, 2:3],
                                                                                                       v_b_tensor)
        loss_c = residual_f(tx_f_tensor, pinn)
        loss = loss_c + loss_i + loss_b
        loss.backward()
        # 获取当前内部迭代次数
        current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
        # 只有当迭代次数变化时才打印
        if current_iter != prev_iter:
            prev_iter = current_iter
            iteration += 1
            print(f"seed:{seed}, Iteration {iteration}: Loss = {loss.item():.8f}")
        return loss


    print("Starting L-BFGS optimization")
    final_loss = optimizer_lbfgs.step(closure)
    end_time=time.time()
    print(f"total time: {end_time-start_time}")
    print("\nOptimization finished!")
    print(f"Final loss: {final_loss.item():.8f}")
    print(f"Total internal iterations: {iteration}")

    pinn.eval()
    tx = np.hstack((T.flatten()[:, None], X.flatten()[:, None]))
    tx_tensor = torch.tensor(tx, dtype=torch.float).to(device)
    with torch.no_grad():
        output = pinn(tx_tensor)
        q_real_pred = output[:, 0:1].cpu().numpy()
        q_imag_pred = output[:, 1:2].cpu().numpy()
        v_pred = output[:, 2:3].cpu().numpy().reshape(-1, 601)
        q_module_pred = np.sqrt(q_real_pred ** 2 + q_imag_pred ** 2).reshape(-1, 601)

    fig, axes = plt.subplots(2, 3, figsize=[15, 7])
    ax11, ax12, ax13 = axes[0]
    ax21, ax22, ax23 = axes[1]

    a11 = ax11.pcolormesh(T, X, q_module, shading='auto', cmap='gist_rainbow')
    ax11.set_title('Exact |q(t,x)|')
    ax11.set_ylabel('x', fontsize=15)
    ax11.set_xlim(-3, 3)
    ax11.set_ylim(-3, 3)
    ax11.scatter(tx_i[:, 0], tx_i[:, 1], color='black', s=8, marker='>')
    ax11.scatter(tx_b[:, 0], tx_b[:, 1], color='black', s=8, marker='.')
    fig.colorbar(a11, ax=ax11)

    a12 = ax12.pcolormesh(T, X, q_module_pred, shading='auto', cmap='gist_rainbow')
    ax12.set_title('Predicted |q\'(t,x)|')
    ax12.set_xlim(-3, 3)
    ax12.set_ylim(-3, 3)
    fig.colorbar(a12, ax=ax12)

    a13 = ax13.pcolormesh(T, X, abs(q_module - q_module_pred), shading='auto', cmap='gist_rainbow')
    ax13.set_title('Absolute Error')
    ax13.set_xlim(-3, 3)
    ax13.set_ylim(-3, 3)
    fig.colorbar(a13, ax=ax13)

    a21 = ax21.pcolormesh(T, X, v, shading='auto', cmap='gist_rainbow')
    ax21.scatter(tx_i[:, 0], tx_i[:, 1], color='black', s=8, marker='>')
    ax21.scatter(tx_b[:, 0], tx_b[:, 1], color='black', s=8, marker='.')
    ax21.set_title('Exact v(t,x)')
    ax21.set_xlabel('t', fontsize=15)
    ax21.set_ylabel('x', fontsize=15)
    ax21.set_xlim(-3, 3)
    ax21.set_ylim(-3, 3)
    fig.colorbar(a21, ax=ax21)

    a22 = ax22.pcolormesh(T, X, v_pred, shading='auto', cmap='gist_rainbow')
    ax22.set_title('Predicted v\'(t,x)')
    ax22.set_xlabel('t', fontsize=15)
    ax22.set_xlim(-3, 3)
    ax22.set_ylim(-3, 3)
    fig.colorbar(a22, ax=ax22)

    a23 = ax23.pcolormesh(T, X, abs(v - v_pred), shading='auto', cmap='gist_rainbow')
    ax23.set_title('Absolute Error')
    ax23.set_xlabel('t', fontsize=15)
    ax23.set_xlim(-3, 3)
    ax23.set_ylim(-3, 3)
    fig.colorbar(a23, ax=ax23)

    plt.savefig(f'first_pinn_{seed}.png')
    plt.close()
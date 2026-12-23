import torch
import torch.nn as nn
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from pyDOE import lhs
import sys

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

data_q=scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/物理守恒PINN/rogue.mat')

q=data_q['q']
q_real=np.real(q)
q_imag=np.imag(q)
q_module=np.sqrt(q_real**2+q_imag**2)

t=data_q['tt']
x=data_q['zz']
T,X=np.meshgrid(t,x)

#初值
t_i=T[:,0:1]
x_i=X[:,0:1]
tx_i=np.hstack((t_i,x_i))
q_real_i=q_real[:,0:1]
q_imag_i=q_imag[:,0:1]

#边值
t_b_u=T[0:1,:].reshape(-1,1)
x_b_u=X[0:1,:].reshape(-1,1)
tx_b_u=np.hstack((t_b_u,x_b_u))
q_real_b_u=q_real[0:1,:].reshape(-1,1)
q_imag_b_u=q_imag[0:1,:].reshape(-1,1)

t_b_l=T[300:301,:].reshape(-1,1)
x_b_l=X[300:301,:].reshape(-1,1)
tx_b_l=np.hstack((t_b_l,x_b_l))
q_real_b_l=q_real[300:301,:].reshape(-1,1)
q_imag_b_l=q_imag[300:301,:].reshape(-1,1)

tx_b=np.vstack((tx_b_u,tx_b_l))
q_real_b=np.vstack((q_real_b_u,q_real_b_l))
q_imag_b=np.vstack((q_imag_b_u,q_imag_b_l))

#边界和初始分别随机抽取50
idx_i = np.random.choice(tx_i.shape[0], 50, replace=False)
tx_i = tx_i[idx_i,:]
q_real_i = q_real_i[idx_i,:]
q_imag_i = q_imag_i[idx_i,:]

idx_b = np.random.choice(tx_b.shape[0], 50, replace=False)
tx_b = tx_b[idx_b,:]
q_real_b = q_real_b[idx_b,:]
q_imag_b = q_imag_b[idx_b,:]

#内部点
samples=lhs(2,10000)
t_f=samples[:,0:1]*6-3
x_f=samples[:,1:2]*3-1.5
tx_f=np.hstack((t_f,x_f))

#变成tensor
tx_i_tensor=torch.tensor(tx_i,dtype=torch.float).to(device)
q_real_i_tensor=torch.tensor(q_real_i,dtype=torch.float).to(device)
q_imag_i_tensor=torch.tensor(q_imag_i,dtype=torch.float).to(device)

tx_b_tensor=torch.tensor(tx_b,dtype=torch.float).to(device)
q_real_b_tensor=torch.tensor(q_real_b,dtype=torch.float).to(device)
q_imag_b_tensor=torch.tensor(q_imag_b,dtype=torch.float).to(device)

tx_f_tensor=torch.tensor(tx_f,dtype=torch.float,requires_grad=True).to(device)

class PINN(nn.Module):
    def __init__(self, ):
        super(PINN, self).__init__()
        self.input = nn.Linear(2, 50)
        self.tanh = nn.Tanh()
        self.output = nn.Linear(50, 2)
        self.block = nn.ModuleList([nn.Linear(50, 50) for _ in range(4)])
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.zeros_(self.input.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        for i in range(4):
            nn.init.xavier_uniform_(self.block[i].weight)
            nn.init.zeros_(self.block[i].bias)

    def forward(self, x):
        x = self.tanh(self.input(x))
        for i in range(4):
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
    # 一阶导数
    grad_a = torch.autograd.grad(
        a,
        points,
        grad_outputs=torch.ones_like(a),
        create_graph=True,
        retain_graph=True
    )[0]
    a_t = grad_a[:, 0:1]
    a_x = grad_a[:, 1:2]
    grad_b = torch.autograd.grad(
        b,
        points,
        grad_outputs=torch.ones_like(b),
        create_graph=True,
        retain_graph=True
    )[0]
    b_t = grad_b[:, 0:1]
    b_x = grad_b[:, 1:2]
    # 二阶导数
    grad_a_x = torch.autograd.grad(
        a_x,
        points,
        grad_outputs=torch.ones_like(a_x),
        create_graph=True,
        retain_graph=True
    )[0]
    a_xt = grad_a_x[:, 0:1]
    a_xx = grad_a_x[:, 1:2]
    
    grad_a_t = torch.autograd.grad(
        a_t,
        points,
        grad_outputs=torch.ones_like(a_t),
        create_graph=True,
        retain_graph=True
    )[0]
    a_tt = grad_a_t[:, 0:1]
    a_tx = grad_a_t[:, 1:2]
    
    grad_b_x = torch.autograd.grad(
        b_x,
        points,
        grad_outputs=torch.ones_like(b_x),
        create_graph=True,
        retain_graph=True
    )[0]
    b_xt = grad_b_x[:, 0:1]
    b_xx = grad_b_x[:, 1:2]
    
    grad_b_t = torch.autograd.grad(
        b_t,
        points,
        grad_outputs=torch.ones_like(b_t),
        create_graph=True,
        retain_graph=True
    )[0]
    b_tt = grad_b_t[:, 0:1]
    b_tx = grad_b_t[:, 1:2]
    
    # 计算方程的损失
    f_pde_re=a_tt-b_x+2*a*(a**2+b**2)
    f_pde_im=b_tt+a_x+2*b*(a**2+b**2)
    f_en=a*a_x+b*b_x+a*b_tt-b*a_tt
    res_f_re = mse(f_pde_re, torch.zeros_like(f_pde_re))
    res_f_im = mse(f_pde_im, torch.zeros_like(f_pde_im))
    res_f_en = mse(f_en,torch.zeros_like(f_en))
    return res_f_re + res_f_im + res_f_en

# for epoch in range(10000):
#     pinn.train()
#     optimizer_adam.zero_grad()
#     output_i=pinn(tx_i_tensor)
#     loss_i=mse(output_i[:,0:1],q_real_i_tensor)+mse(output_i[:,1:2],q_imag_i_tensor)
#     output_b=pinn(tx_b_tensor)
#     loss_b=mse(output_b[:,0:1],q_real_b_tensor)+mse(output_b[:,1:2],q_imag_b_tensor)
#     mse_f=residual_f(tx_f_tensor,pinn)
#     L1=loss_i+loss_b+mse_f
#     L1.backward()
#     optimizer_adam.step()
#     current_lr = optimizer_adam.param_groups[0]['lr']
#     print(f'Epoch [{epoch+1}/{10000}], Loss: {L1.item()},LR: {current_lr}')

iteration = 0
prev_iter = -1
pinn.train()
def closure():
    global iteration, prev_iter
    optimizer_lbfgs.zero_grad()
    output_i=pinn(tx_i_tensor)
    loss_i=mse(output_i[:,0:1],q_real_i_tensor)+mse(output_i[:,1:2],q_imag_i_tensor)
    output_b=pinn(tx_b_tensor)
    loss_b=mse(output_b[:,0:1],q_real_b_tensor)+mse(output_b[:,1:2],q_imag_b_tensor)
    mse_f=residual_f(tx_f_tensor,pinn)
    loss=loss_i+loss_b+mse_f
    loss.backward()
    # 获取当前内部迭代次数
    current_iter = optimizer_lbfgs.state_dict()['state'][0].get('n_iter', 0)
    # 只有当迭代次数变化时才打印
    if current_iter != prev_iter:
        prev_iter = current_iter
        iteration += 1
        print(f"seed, Iteration {iteration}: Loss = {loss.item():.8f}")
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
    q_module_pred=np.sqrt(q_real_pred**2+q_imag_pred**2).reshape(-1,601)


fig, (ax11, ax12,ax13) = plt.subplots(1, 3, figsize=[20,5],sharey=True)


a11 = ax11.pcolormesh(T, X, q_module, shading='auto', cmap='gist_rainbow')
ax11.set_title('Exact |q(t,x)|')
ax11.set_ylabel('x',fontsize=15)
ax11.set_xlim(-3,3)
ax11.set_ylim(-1.5,1.5)
fig.colorbar(a11, ax=ax11)

a12 = ax12.pcolormesh(T, X, q_module_pred, shading='auto', cmap='gist_rainbow')
ax12.set_title('Predicted |q\'(t,x)|')
ax12.set_xlim(-3,3)
ax11.set_ylim(-1.5,1.5)
fig.colorbar(a12, ax=ax12)

a13 = ax13.pcolormesh(T, X, abs(q_module - q_module_pred), shading='auto', cmap='gist_rainbow')
ax13.set_title('Absolute Error')
ax13.set_xlim(-3,3)
ax11.set_ylim(-1.5,1.5)
fig.colorbar(a13, ax=ax13)

plt.show()
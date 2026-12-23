import torch
import torch.nn as nn
import numpy as np
import scipy.io


device = torch.device("cuda")

data_q = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new2/second_q.mat')
data_v = scipy.io.loadmat('W:/documents/dev/python/pinns_ssh/K2/new2/second_v.mat')

q = data_q['q2']
q_real = np.real(q)
q_imag = np.imag(q)
q_module = np.sqrt(q_real ** 2 + q_imag ** 2)
v = data_v['v2']

t = data_v['tt']
x = data_v['xx']
x=np.flip(x)
x=x.T
t=np.ones_like(x)
t=t*(0)

tx=np.hstack((t,x))
tx_tensor = torch.tensor(tx, dtype=torch.float).to(device)


class ResBlock(nn.Module):
    def __init__(self):
        super(ResBlock, self).__init__()
        self.fc1 = nn.Linear(100, 100)
        self.fc2 = nn.Linear(100, 100)
        self.tanh = nn.Tanh()
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
    def forward(self, x):
        x0 = x
        x1 = self.tanh(self.fc1(x))
        x2 = self.fc2(x1)
        x3 = self.tanh(x2 * x0 + x0)
        return x3
class PINN(nn.Module):
    def __init__(self, ):
        super(PINN, self).__init__()
        self.input = nn.Linear(2, 100)
        self.tanh = nn.Tanh()
        self.output = nn.Linear(100, 3)
        self.block = nn.ModuleList([ResBlock() for _ in range(5)])
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.zeros_(self.input.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self, x):
        x = self.tanh(self.input(x))
        for i in range(5):
            x = self.block[i](x)
        out = self.output(x)
        return out
    
pinn = PINN()
pinn.load_state_dict(torch.load('W:/documents/dev/python/pinns_ssh/draw_time2/second_nrc30.pth',map_location="cuda:0", weights_only=True))
pinn.to(device)
pinn.eval()
with torch.no_grad():
    output=pinn(tx_tensor)
    q_real_pred=output[:,0:1].cpu().numpy()
    q_imag_pred=output[:,1:2].cpu().numpy()
    v_pred=output[:,2:3].cpu().numpy()
    q_module_pred=np.sqrt(q_real_pred**2+q_imag_pred**2)
    
q_module_pred=q_module_pred.flatten()
np.save("W:/documents/dev/python/pinns_ssh/draw_time2/data/q_nrc_t0",q_module_pred)
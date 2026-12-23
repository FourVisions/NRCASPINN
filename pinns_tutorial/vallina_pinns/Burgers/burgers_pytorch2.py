import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim.lbfgs
from torch.utils.data import TensorDataset,DataLoader
from pyDOE import lhs
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap

device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


data = scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/Burgers/burgers_shock.mat')

x = np.linspace(-1, 1, 256)
t = np.linspace(0, 1, 100)
X_, T_ = np.meshgrid(x,t) # (100,256)

X=X_.flatten()[:, None] #(25600, 1)
T=T_.flatten()[:, None] #(25600, 1)

xt = np.hstack((X, T))  # (25600, 2)

u_exact = np.real(data['usol']).T # (100, 256)

#t=0初值点
idx_init = np.where(xt[:, 1]==0)[0]
xt_init = xt[idx_init] # (256, 2)
x_init=xt_init[:,0:1]
t_init=xt_init[:,1:2]
u_init = -np.sin(np.pi*xt_init[:, 0:1])   # (256, 1)

#x=1,x=-1边界值点
idx_bc = np.where((xt[:, 0]==1.0)|(xt[:, 0]==-1.0))[0]
xt_bc = xt[idx_bc]  # (200, 2)
x_bc=xt_bc[:,0:1]
t_bc=xt_bc[:,1:2]
u_bc = np.zeros((xt_bc.shape[0], 1))  # (200, 1)

samples=lhs(2,2000)
samples_x=samples[:,0:1]*2-1
samples_t=samples[:,1:2]
collocation_points = np.hstack((samples_x,samples_t)) #(2000,2)
collocation_points_tensor=torch.tensor(collocation_points,dtype=torch.float32,requires_grad=True).to(device)

xt_train=np.vstack((xt_init,xt_bc)) #(456,2)
u_train=np.vstack((u_init,u_bc)) #(456,1)
xt_train_tensor=torch.tensor(xt_train,dtype=torch.float32).to(device)
u_train_tensor=torch.tensor(u_train,dtype=torch.float32).to(device)
train_dataset=TensorDataset(xt_train_tensor,u_train_tensor)
train_loader=DataLoader(dataset=train_dataset,batch_size=32,shuffle=True)


class pinns(nn.Module):
    def __init__(self,):
        super(pinns,self).__init__()
        self.activation=nn.SELU()
        self.linear_layer1=nn.Linear(2,40)
        self.linear_layer2=nn.Linear(40,40)
        self.linear_layer3=nn.Linear(40,40)
        self.linear_layer4=nn.Linear(40,40)
        self.linear_layer5=nn.Linear(40,40)
        self.linear_layer6=nn.Linear(40,40)
        self.linear_layer7=nn.Linear(40,40)
        self.linear_layer8=nn.Linear(40,40)
        self.linear_layer9=nn.Linear(40,1)
    def forward(self,input):
        out=self.activation(self.linear_layer1(input))
        out=self.activation(self.linear_layer2(out))
        out=self.activation(self.linear_layer3(out))
        out=self.activation(self.linear_layer4(out))
        out=self.activation(self.linear_layer5(out))
        out=self.activation(self.linear_layer6(out))
        out=self.activation(self.linear_layer7(out))
        out=self.activation(self.linear_layer8(out))
        output=self.activation(self.linear_layer9(out))
        return output


net=pinns().to(device)
mse=nn.MSELoss()
optimizer=torch.optim.LBFGS(net.parameters(),lr=1)

def pde_loss(collocation_points):
    u=net(collocation_points)
    grad=torch.autograd.grad(outputs=u,inputs=collocation_points,grad_outputs=torch.ones_like(u),create_graph=True,retain_graph=True,only_inputs=True)[0]
    du_dx=grad[:,0].view(-1,1)
    du_dt=grad[:,1].view(-1,1)
    d2u_dx2=torch.autograd.grad(outputs=du_dx,inputs=collocation_points,grad_outputs=torch.ones_like(du_dx),create_graph=True,retain_graph=True,only_inputs=True)[0][:,0].view(-1,1)
    residual=du_dt+u*du_dx-0.005*d2u_dx2
    return mse(residual,torch.zeros_like(residual))

for epoch in range(10000):
    running_loss=0
    net.train()
    for input,label in train_loader:
        def closure():
            optimizer.zero_grad()
            output=net(xt_train_tensor)
            loss1=mse(output,u_train_tensor)
            loss2=pde_loss(collocation_points=collocation_points_tensor)
            loss=loss1+loss2
            loss.backward()
            return loss
        optimizer.step(closure)
        running_loss+=closure().item()
    avg_loss=running_loss
    # adjust_lr(optimizer=optimizer,loss=avg_loss,start_lr=0.001)
    print(f'第{epoch+1}次，损失为{avg_loss}')


net.eval()
xt_tensor=torch.tensor(xt,dtype=torch.float32).to(device)
u_pred_tensor=net(xt_tensor)
u_pred=u_pred_tensor.detach().cpu().numpy()


fig = plt.figure(figsize=[15,5])
axes = fig.subplots(1,3, sharex=False, sharey=False)

img1 = axes[0].scatter(xt[:,0:1],xt[:,1:2], c=u_exact.flatten()[:, None], cmap='jet', vmax=1, vmin=-1, s=5)
axes[0].set_title('Reference solution', fontsize=15)
axes[0].set_xlabel('x', fontsize=15)
axes[0].set_ylabel('t', fontsize=15)
plt.colorbar(img1, ax=axes[0])

img2 = axes[1].scatter(xt[:,0:1],xt[:,1:2], c=u_pred, cmap='jet', vmax=1, vmin=-1, s=5)
axes[1].set_title('PINNs prediction', fontsize=15)
axes[1].set_xlabel('x', fontsize=15)
axes[1].set_ylabel('t', fontsize=15)
plt.colorbar(img2, ax=axes[1])

img3 = axes[2].scatter(xt[:,0:1],xt[:,1:2], c=u_exact.flatten()[:, None]-u_pred, cmap='seismic', vmax=0.01, vmin=-0.01,s=5)
axes[2].set_title('Error', fontsize=15)
axes[2].set_xlabel('x', fontsize=15)
axes[2].set_ylabel('t', fontsize=15)
plt.colorbar(img3, ax=axes[2])

plt.show()

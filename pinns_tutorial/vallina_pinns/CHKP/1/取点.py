import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset,DataLoader
from pyDOE import lhs
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap

data=scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/rogue1.mat')
datay=scipy.io.loadmat('W:/documents/dev/python/pinns_tutorial/vallina_pinns/CHKP/rogue1_t-init.mat')

t=data['tt'].flatten()[:,None]
x=data['xx'].flatten()[:,None]
y=data['yy'].flatten()[:,None]
exact=data['u']#(65,65,65)
exact_init=datay['u']#(65,65)
X,Y,T=np.meshgrid(x,y,t)
A,B=np.meshgrid(x,y)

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
xyt_1=[]
u_1=[]
for i in range(274625):
    if -1<xyt_star[i][0]<1 and -1<xyt_star[i][1]<1:
        xyt_1.append(xyt_star[i])
        u_1.append(u_star[i])
xyt_1=np.array(xyt_1)
u_1=np.array(u_1)

##############################################################  
xyt_ibg = np.vstack([xyt_t_negetive1, xyt_x_negetive4, xyt_x_positive4, xyt_y_negetive4, xyt_y_positive4,xyt_1])#(35750, 3)
u_ibg = np.vstack([u_t_negetive1, u_x_negetive4, u_x_positive4, u_y_negetive4, u_y_positive4, u_1])#(35750, 1)

idx = np.random.choice(xyt_ibg.shape[0], 40,replace=False)
xyt_ibg = xyt_ibg[idx,:]
u_ibg = u_ibg[idx,:]

samples=lhs(3,7000)
x_c=samples[:,0:1]*8-4
y_c=samples[:,1:2]*8-4
t_c=samples[:,2:3]*2-1
xyt_c=np.hstack((x_c,y_c,t_c))
print(xyt_c.size())

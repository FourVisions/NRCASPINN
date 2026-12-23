import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs
import tensorflow as tf

X=np.linspace(-4,4,64)
Y=np.linspace(-4,4,64)
T=np.linspace(-1,1,32)
X_,Y_,T_=np.meshgrid(X,Y,T)

X=X_.flatten()[:,None]
Y=Y_.flatten()[:,None]
T=T_.flatten()[:,None]

xyt=np.hstack((X,Y,T)) #(131072, 3)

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

samples=lhs(3,5000)
x_c=samples[:,0:1]*8-4
y_c=samples[:,1:2]*8-4
t_c=samples[:,2:3]*2-1

############################################################################
#把所有的数据转换成tensor
############################################################################
x_bi_tensor,y_bi_tensor,t_bi_tensor,u_bi_tensor,x_c_tensor,y_c_tensor,t_c_tensor=map(lambda x:tf.convert_to_tensor(x,dtype=tf.float64),[x_bi,y_bi,t_bi,u_bi,x_c,y_c,t_c])
print(x_bi_tensor)
print(y_bi_tensor)
print(t_bi_tensor)
print(u_bi_tensor)
print(x_c_tensor)
print(y_c_tensor)
print(t_c_tensor)





import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pyDOE import lhs
import time

# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

tf.keras.backend.set_floatx("float64")

############################################################################
#初值点和边界点
############################################################################
X=np.linspace(-4,4,32)
Y=np.linspace(-4,4,32)
T=np.linspace(-1,1,16)
X_,Y_,T_=np.meshgrid(X,Y,T)

X=X_.flatten()[:,None]
Y=Y_.flatten()[:,None]
T=T_.flatten()[:,None]

xyt=np.hstack((X,Y,T)) # (131072, 3)

idx_init = np.where(xyt[:, 2]==-1)[0]
xyt_init = xyt[idx_init] # (4096, 3)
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
############################################################################
#内部点，使用拉丁超立方采样
############################################################################
samples1=lhs(3,2000)
x_c1=samples1[:,0:1]*8-4
y_c1=samples1[:,1:2]*8-4
t_c1=samples1[:,2:3]*2-1

samples2=lhs(3,2000)
x_c2=samples2[:,0:1]*2-1
y_c2=samples2[:,1:2]*2-1
t_c2=samples2[:,2:3]-0.5

x_c=np.vstack((x_c1,x_c2))
y_c=np.vstack((y_c1,y_c2))
t_c=np.vstack((t_c1,t_c2))

############################################################################
#把所有的数据转换成tensor
############################################################################
x_bi_tensor,y_bi_tensor,t_bi_tensor,u_bi_tensor,x_c_tensor,y_c_tensor,t_c_tensor=map(lambda x:tf.convert_to_tensor(x,dtype=tf.float64),[x_bi,y_bi,t_bi,u_bi,x_c,y_c,t_c])


############################################################################
#神经网络，十层，每层二十个神经元
############################################################################
inputs = keras.Input(shape=(3,))
hidden_layers=[]
for _ in range(5):
    hidden_layers.append(layers.Dense(10, activation='tanh',dtype='float64'))
x_forward=hidden_layers[0](inputs)
for layer in hidden_layers[1:]:
    x_forward = layer(x_forward)
outputs = layers.Dense(1,dtype='float64')(x_forward)
model = keras.Model(inputs=inputs, outputs=outputs, name="pinns")  
model.summary()

############################################################################
#各种损失函数
############################################################################
@tf.function
def mse(u_exact,u_predicted):
    return tf.reduce_mean(tf.square(u_exact-u_predicted))

@tf.function
def fun_bi_loss(x,y,t,u_exact):
    u_predicted = model(tf.concat([x,y,t],axis=1))
    return mse(u_exact,u_predicted)

@tf.function
def fun_pde_loss(x,y,t):
    with tf.GradientTape(persistent=True) as tape1:
        tape1.watch(x)
        tape1.watch(y)
        tape1.watch(t)
        u=model(tf.concat([x,y,t],axis=1))
        du_dt=tape1.gradient(u,t)
        du_dx=tape1.gradient(u,x)
        du_dy=tape1.gradient(u,y)
        du_dydy=tape1.gradient(du_dy,y)
        du_dxdx=tape1.gradient(du_dx,x)
        du_dxdxdt=tape1.gradient(du_dxdx,t)
        f=du_dt+2*du_dx-6*u*du_dx-du_dxdxdt
        df_dx=tape1.gradient(f,x)
    F=df_dx+du_dydy
    pde_loss=mse(F,0)
    del tape1
    return pde_loss

opt = tf.keras.optimizers.Adam(learning_rate=2e-3)

@tf.function
def train_once(x_bi_,y_bi_,t_bi_,u_bi_,x_c_,y_c_,t_c_):
    with tf.GradientTape() as tape:
        total_loss_=fun_bi_loss(x_bi_,y_bi_,t_bi_,u_bi_)+fun_pde_loss(x_c_,y_c_,t_c_)
    grads=tape.gradient(total_loss_,model.trainable_variables)
    opt.apply_gradients(zip(grads,model.trainable_variables))
    return total_loss_

if __name__=="__main__":
    start_time=time.time()
    for epoch in range(5000):
        total_loss=train_once(x_bi_tensor,y_bi_tensor,t_bi_tensor,u_bi_tensor,x_c_tensor,y_c_tensor,t_c_tensor)
        print("step: ", epoch, " loss: ", total_loss.numpy())
        if total_loss<0.001:
            break
    end_time=time.time()-start_time
    print(end_time-start_time)
    model.save("C:/Users/20838/Desktop/pinns/adaptive_sampling_pinns/CHKP/pinns")



















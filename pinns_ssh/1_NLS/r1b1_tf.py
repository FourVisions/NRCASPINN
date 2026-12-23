import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model
from pyDOE import lhs
import sys

# 配置 GPU
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# 加载数据
data = scipy.io.loadmat('NLSE_RW1_B1_b0.02.mat')

t = data['T'].flatten()
x = data['X'].flatten()
x = np.flip(x)
Q = data['q_mat']
U = np.real(Q)
V = np.imag(Q)
H = np.sqrt(U ** 2 + V ** 2)

# 时间分段
t1 = t[0:101]
t2 = t[100:176]
t3 = t[175:226]
t4 = t[225:301]
t5 = t[300:401]

T, X = np.meshgrid(t, x)

# 第一部分数据准备
t1i = T[:, 0:1]
x1i = X[:, 0:1]
u1i = U[:, 0:1]
v1i = V[:, 0:1]
tx1i = np.hstack((t1i, x1i))

t1bu = T[0:1, 0:101].reshape(-1, 1)
x1bu = X[0:1, 0:101].reshape(-1, 1)
u1bu = U[0:1, 0:101].reshape(-1, 1)
v1bu = V[0:1, 0:101].reshape(-1, 1)

t1bl = T[511:512, 0:101].reshape(-1, 1)
x1bl = X[511:512, 0:101].reshape(-1, 1)
u1bl = U[511:512, 0:101].reshape(-1, 1)
v1bl = V[511:512, 0:101].reshape(-1, 1)

t1b = np.vstack((t1bu, t1bl))
x1b = np.vstack((x1bu, x1bl))
u1b = np.vstack((u1bu, u1bl))
v1b = np.vstack((v1bu, v1bl))
tx1b = np.hstack((t1b, x1b))

tx1ib = np.vstack((tx1i, tx1b))
u1ib = np.vstack((u1i, u1b))
v1ib = np.vstack((v1i, v1b))

samples = lhs(2, 2000)
t1c = samples[:, 0:1] * 2 - 4
x1c = samples[:, 1:2] * 8 - 4
tx1c = np.hstack((t1c, x1c))

t1f = T[:, 100:101]
x1f = X[:, 100:101]
u1f = U[:, 100:101]
v1f = V[:, 100:101]
tx1f = np.hstack((t1f, x1f))

"""第二部分"""
# 初值
t2i=T[:,100:101]
x2i=X[:,100:101]
u2i=U[:,100:101]
v2i=V[:,100:101]
tx2i=np.hstack((t2i,x2i))
# 上边界
t2bu=T[0:1,100:176].reshape(-1,1)
x2bu=X[0:1,100:176].reshape(-1,1)
u2bu=U[0:1,100:176].reshape(-1,1)
v2bu=V[0:1,100:176].reshape(-1,1)
# 下边界
t2bl=T[511:512,100:176].reshape(-1,1)
x2bl=X[511:512,100:176].reshape(-1,1)
u2bl=U[511:512,100:176].reshape(-1,1)
v2bl=V[511:512,100:176].reshape(-1,1)
t2b=np.vstack((t2bu,t2bl)) #(202,1)
x2b=np.vstack((x2bu,x2bl))
u2b=np.vstack((u2bu,u2bl))
v2b=np.vstack((v2bu,v2bl))
tx2b=np.hstack((t2b,x2b))
# IB
tx2ib=np.vstack((tx2i,tx2b))
u2ib=np.vstack((u2i,u2b))
v2ib=np.vstack((v2i,v2b))

# 配置点
samples=lhs(2,2500)
t2c=samples[:,0:1]*(1.5)-2
x2c=samples[:,1:2]*8-4
tx2c=np.hstack((t2c,x2c))

# interface
t2f=T[:,175:176]
x2f=X[:,175:176]
u2f=U[:,175:176]
v2f=V[:,175:176]
tx2f=np.hstack((t2f,x2f))

"""第三部分"""
# 初值
t3i=T[:,175:176]
x3i=X[:,175:176]
u3i=U[:,175:176]
v3i=V[:,175:176]
tx3i=np.hstack((t3i,x3i))

# 上边界
t3bu=T[0:1,175:226].reshape(-1,1)
x3bu=X[0:1,175:226].reshape(-1,1)
u3bu=U[0:1,175:226].reshape(-1,1)
v3bu=V[0:1,175:226].reshape(-1,1)
# 下边界
t3bl=T[511:512,175:226].reshape(-1,1)
x3bl=X[511:512,175:226].reshape(-1,1)
u3bl=U[511:512,175:226].reshape(-1,1)
v3bl=V[511:512,175:226].reshape(-1,1)
t3b=np.vstack((t3bu,t3bl)) #(202,1)
x3b=np.vstack((x3bu,x3bl))
u3b=np.vstack((u3bu,u3bl))
v3b=np.vstack((v3bu,v3bl))
tx3b=np.hstack((t3b,x3b))
# IB
tx3ib=np.vstack((tx3i,tx3b))
u3ib=np.vstack((u3i,u3b))
v3ib=np.vstack((v3i,v3b))

# 配置点
samples=lhs(2,3000)
t3c=samples[:,0:1] - 0.5
x3c=samples[:,1:2]*8-4
tx3c=np.hstack((t3c,x3c))

# interface
t3f=T[:,225:226]
x3f=X[:,225:226]
u3f=U[:,225:226]
v3f=V[:,225:226]
tx3f=np.hstack((t3f,x3f))

# G
t3g=T[127:385,175:226].flatten()[:,None]
x3g=X[127:385,175:226].flatten()[:,None]
u3g=U[127:385,175:226].flatten()[:,None]
v3g=V[127:385,175:226].flatten()[:,None]
tx3g=np.hstack((t3g,x3g))

idx_g = np.random.choice(tx3g.shape[0],50,replace=False)
tx3g = tx3g[idx_g,:]
u3g = u3g[idx_g,:]
v3g = v3g[idx_g,:]

"""第四部分"""
# 初值
t4i=T[:,225:226]
x4i=X[:,225:226]
u4i=U[:,225:226]
v4i=V[:,225:226]
tx4i=np.hstack((t4i,x4i))
# 上边界
t4bu=T[0:1,225:301].reshape(-1,1)
x4bu=X[0:1,225:301].reshape(-1,1)
u4bu=U[0:1,225:301].reshape(-1,1)
v4bu=V[0:1,225:301].reshape(-1,1)
# 下边界
t4bl=T[511:512,225:301].reshape(-1,1)
x4bl=X[511:512,225:301].reshape(-1,1)
u4bl=U[511:512,225:301].reshape(-1,1)
v4bl=V[511:512,225:301].reshape(-1,1)
t4b=np.vstack((t4bu,t4bl)) #(202,1)
x4b=np.vstack((x4bu,x4bl))
u4b=np.vstack((u4bu,u4bl))
v4b=np.vstack((v4bu,v4bl))
tx4b=np.hstack((t4b,x4b))
# IB
tx4ib=np.vstack((tx4i,tx4b))
u4ib=np.vstack((u4i,u4b))
v4ib=np.vstack((v4i,v4b))

# 配置点
samples=lhs(2,3500)
t4c=samples[:,0:1]*(1.5)+0.5
x4c=samples[:,1:2]*8-4
tx4c=np.hstack((t4c,x4c))

# interface
t4f=T[:,300:301]
x4f=X[:,300:301]
u4f=U[:,300:301]
v4f=V[:,300:301]
tx4f=np.hstack((t4f,x4f))

"""第五部分"""
# 初值
t5i=T[:,300:301]
x5i=X[:,300:301]
u5i=U[:,300:301]
v5i=V[:,300:301]
tx5i=np.hstack((t5i,x5i))
# 上边界
t5bu=T[0:1,300:401].reshape(-1,1)
x5bu=X[0:1,300:401].reshape(-1,1)
u5bu=U[0:1,300:401].reshape(-1,1)
v5bu=V[0:1,300:401].reshape(-1,1)
# 下边界
t5bl=T[511:512,300:401].reshape(-1,1)
x5bl=X[511:512,300:401].reshape(-1,1)
u5bl=U[511:512,300:401].reshape(-1,1)
v5bl=V[511:512,300:401].reshape(-1,1)
t5b=np.vstack((t5bu,t5bl)) #(202,1)
x5b=np.vstack((x5bu,x5bl))
u5b=np.vstack((u5bu,u5bl))
v5b=np.vstack((v5bu,v5bl))
tx5b=np.hstack((t5b,x5b))
# IB
tx5ib=np.vstack((tx5i,tx5b))
u5ib=np.vstack((u5i,u5b))
v5ib=np.vstack((v5i,v5b))

# 配置点
samples=lhs(2,2000)
t5c=samples[:,0:1]*2+2
x5c=samples[:,1:2]*8-4
tx5c=np.hstack((t5c,x5c))

# interface
t5f=T[:,400:401]
x5f=X[:,400:401]
u5f=U[:,400:401]
v5f=V[:,400:401]
tx5f=np.hstack((t5f,x5f))

# 测试集
tx_test = np.hstack((T.flatten()[:, None], X.flatten()[:, None]))

class ResBlock(tf.keras.layers.Layer):
    def __init__(self, units=80):
        super(ResBlock, self).__init__()
        self.dense = Dense(units, activation='tanh',
                        kernel_initializer='glorot_uniform',
                        bias_initializer='zeros')
    
    def call(self, inputs):
        x = self.dense(inputs)
        x = inputs*x
        return x + inputs

def create_TDD_model():
    inputs = Input(shape=(2,))
    x = Dense(80, activation='tanh', 
            kernel_initializer='glorot_uniform')(inputs)
    for _ in range(8):
        x = ResBlock(80)(x)
    outputs = Dense(2)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

tdd1 = create_TDD_model()
tdd2 = create_TDD_model()
tdd3 = create_TDD_model()
tdd4 = create_TDD_model()
tdd5 = create_TDD_model()

def residual_f(collocation_points, model):
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(collocation_points)
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch(collocation_points)
            uv = model(collocation_points)
            u = uv[:, 0:1]
            v = uv[:, 1:2]
        # 一阶导数
        grads_u = tape1.gradient(u, [collocation_points], output_gradients=[tf.ones_like(u)])[0]
        du_dt = grads_u[:, 0:1]
        du_dx = grads_u[:, 1:2]
        
        grads_v = tape1.gradient(v, [collocation_points], output_gradients=[tf.ones_like(v)])[0]
        dv_dt = grads_v[:, 0:1]
        dv_dx = grads_v[:, 1:2]
    
    # 二阶导数
    d2u_dx2 = tape2.gradient(du_dx, collocation_points, output_gradients=tf.ones_like(du_dx))[:, 1]
    d2v_dx2 = tape2.gradient(dv_dx, collocation_points, output_gradients=tf.ones_like(dv_dx))[:, 1]
    
    del tape1
    del tape2
    
    d2u_dx2 = tf.expand_dims(d2u_dx2, axis=-1)
    d2v_dx2 = tf.expand_dims(d2v_dx2, axis=-1)
    
    f_u = du_dt + 0.5 * d2v_dx2 + (u ** 2 + v ** 2) * v
    f_v = dv_dt - 0.5 * d2u_dx2 - (u ** 2 + v ** 2) * u
    
    return tf.reduce_mean(f_u**2) + tf.reduce_mean(f_v**2)

def train_one_net(tx_ib_train, u_ib_true, v_ib_true, tx_f_train, u_f_true, v_f_true, tx_internal, model, optimizer, subidx, tx_g_train=None, u_g_true=None, v_g_true=None):
    # 转换为TensorFlow张量
    tx_ib_train = tf.convert_to_tensor(tx_ib_train, dtype=tf.float32)
    u_ib_true = tf.convert_to_tensor(u_ib_true, dtype=tf.float32)
    v_ib_true = tf.convert_to_tensor(v_ib_true, dtype=tf.float32)
    tx_f_train = tf.convert_to_tensor(tx_f_train, dtype=tf.float32)
    u_f_true = tf.convert_to_tensor(u_f_true, dtype=tf.float32)
    v_f_true = tf.convert_to_tensor(v_f_true, dtype=tf.float32)
    tx_internal = tf.convert_to_tensor(tx_internal, dtype=tf.float32)
    
    if tx_g_train is not None:
        tx_g_train = tf.convert_to_tensor(tx_g_train, dtype=tf.float32)
        u_g_true = tf.convert_to_tensor(u_g_true, dtype=tf.float32)
        v_g_true = tf.convert_to_tensor(v_g_true, dtype=tf.float32)
    for epoch in range(10000):
        with tf.GradientTape() as tape:
            # 边界损失
            uv_ib_pred = model(tx_ib_train, training=True)
            u_ib_pred = uv_ib_pred[:, 0:1]
            v_ib_pred = uv_ib_pred[:, 1:2]
            loss_ib = tf.reduce_mean((u_ib_pred - u_ib_true)**2) + tf.reduce_mean((v_ib_pred - v_ib_true)**2)
            
            # 界面损失
            uv_f_pred = model(tx_f_train, training=True)
            u_f_pred = uv_f_pred[:, 0:1]
            v_f_pred = uv_f_pred[:, 1:2]
            loss_f = tf.reduce_mean((u_f_pred - u_f_true)**2) + tf.reduce_mean((v_f_pred - v_f_true)**2)
            
            # 物理约束损失
            loss_c = residual_f(tx_internal, model)
            
            # 总损失
            total_loss = loss_ib + loss_f + loss_c
            
            # 如果有大梯度点
            if tx_g_train is not None:
                uv_g_pred = model(tx_g_train, training=True)
                u_g_pred = uv_g_pred[:, 0:1]
                v_g_pred = uv_g_pred[:, 1:2]
                loss_g = tf.reduce_mean((u_g_pred - u_g_true)**2) + tf.reduce_mean((v_g_pred - v_g_true)**2)
                total_loss += loss_g

        grads = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        print(f'Training net {subidx}, Epoch {epoch}, Loss: {total_loss.numpy():.6f}')

optimizer1 = tf.keras.optimizers.Adam(learning_rate=0.001)
optimizer2 = tf.keras.optimizers.Adam(learning_rate=0.001)
optimizer3 = tf.keras.optimizers.Adam(learning_rate=0.001)
optimizer4 = tf.keras.optimizers.Adam(learning_rate=0.001)
optimizer5 = tf.keras.optimizers.Adam(learning_rate=0.001)

train_one_net(tx1ib, u1ib, v1ib, tx1f, u1f, v1f, tx1c, tdd1, optimizer1, 1)
train_one_net(tx2ib, u2ib, v2ib, tx2f, u2f, v2f, tx2c, tdd2, optimizer2, 2)
train_one_net(tx3ib, u3ib, v3ib, tx3f, u3f, v3f, tx3c, tdd3, optimizer3, 3)
train_one_net(tx4ib, u4ib, v4ib, tx4f, u4f, v4f, tx4c, tdd4, optimizer4, 4)
train_one_net(tx5ib, u5ib, v5ib, tx5f, u5f, v5f, tx5c, tdd5, optimizer5, 5)

uv_pred = np.zeros((tx_test.shape[0], 2))
# 创建索引数组
indices = np.arange(tx_test.shape[0])
# 为每个时间区间创建掩码
mask1 = (tx_test[:, 0] >= -4) & (tx_test[:, 0] < -2)
mask2 = (tx_test[:, 0] > -2) & (tx_test[:, 0] < -0.5)
mask3 = (tx_test[:, 0] > -0.5) & (tx_test[:, 0] < 0.5)
mask4 = (tx_test[:, 0] > 0.5) & (tx_test[:, 0] < 2)
mask5 = (tx_test[:, 0] >= 2)
# 边界点掩码
boundary_mask1 = (tx_test[:, 0] == -2)
boundary_mask2 = (tx_test[:, 0] == -0.5)
boundary_mask3 = (tx_test[:, 0] == 0.5)
boundary_mask4 = (tx_test[:, 0] == 2)

# 预测非界区域
if np.any(mask1):
    uv_pred[mask1] = tdd1.predict(tx_test[mask1], verbose=0)
if np.any(mask2):
    uv_pred[mask2] = tdd2.predict(tx_test[mask2], verbose=0)
if np.any(mask3):
    uv_pred[mask3] = tdd3.predict(tx_test[mask3], verbose=0)
if np.any(mask4):
    uv_pred[mask4] = tdd4.predict(tx_test[mask4], verbose=0)
if np.any(mask5):
    uv_pred[mask5] = tdd5.predict(tx_test[mask5], verbose=0)

# 预测边界取平均
if np.any(boundary_mask1):
    pred1 = tdd1.predict(tx_test[boundary_mask1], verbose=0)
    pred2 = tdd2.predict(tx_test[boundary_mask1], verbose=0)
    uv_pred[boundary_mask1] = (pred1 + pred2) / 2
if np.any(boundary_mask2):
    pred2 = tdd2.predict(tx_test[boundary_mask2], verbose=0)
    pred3 = tdd3.predict(tx_test[boundary_mask2], verbose=0)
    uv_pred[boundary_mask2] = (pred2 + pred3) / 2
if np.any(boundary_mask3):
    pred3 = tdd3.predict(tx_test[boundary_mask3], verbose=0)
    pred4 = tdd4.predict(tx_test[boundary_mask3], verbose=0)
    uv_pred[boundary_mask3] = (pred3 + pred4) / 2
if np.any(boundary_mask4):
    pred4 = tdd4.predict(tx_test[boundary_mask4], verbose=0)
    pred5 = tdd5.predict(tx_test[boundary_mask4], verbose=0)
    uv_pred[boundary_mask4] = (pred4 + pred5) / 2
print(f"Completed prediction of {tx_test.shape[0]} points")

u_pred = uv_pred[:, 0].reshape(H.shape)
v_pred = uv_pred[:, 1].reshape(H.shape)
h_pred = np.sqrt(u_pred**2 + v_pred**2)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=[15, 5])
a1 = ax1.pcolormesh(T, X, H, shading='auto', cmap='viridis')
fig.colorbar(a1, ax=ax1)
ax1.set_title('Ground Truth')

a2 = ax2.pcolormesh(T, X, h_pred, shading='auto', cmap='viridis')
fig.colorbar(a2, ax=ax2)
ax2.set_title('Prediction')

a3 = ax3.pcolormesh(T, X, np.abs(H - h_pred), shading='auto', cmap='viridis')
fig.colorbar(a3, ax=ax3)
ax3.set_title('Absolute Error')

plt.tight_layout()
plt.savefig('comparison.png')
plt.show()
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pyDOE import lhs
from scipy.interpolate import griddata

pinns=keras.models.load_model("C:/Users/20838/Desktop/pinns/vallina_pinns/CHKP/pinns")

samples=lhs(2,1000000)
x_c=samples[:,0:1]*8-4
y_c=samples[:,1:2]*8-4
t_c=np.zeros((1000000,1),dtype=float)

x_c_tensor=tf.convert_to_tensor(x_c)
y_c_tensor=tf.convert_to_tensor(y_c)
t_c_tensor=tf.convert_to_tensor(t_c)
u_pred=pinns(tf.concat([x_c_tensor,y_c_tensor,t_c_tensor],axis=1))
u_pred=u_pred.numpy()


# 假设u, x, y是形状为(20000, 1)的numpy数组
# 将数组转换为一维
x = x_c.ravel()
y = y_c.ravel()
u = u_pred.ravel()

# 生成插值网格
xi = np.linspace(-4, 4, 100)
yi = np.linspace(-4, 4, 100)
X, Y = np.meshgrid(xi, yi)

# 使用线性插值生成网格数据
U = griddata((x, y), u, (X, Y), method='linear')

# 创建画布和子图
plt.figure(figsize=(12, 5))

# 散点图
plt.subplot(1, 2, 1)
scatter = plt.scatter(x, y, c=u, s=1, cmap='jet', edgecolor='none')
plt.colorbar(scatter, label='u value')
plt.title('Scatter Plot of u')
plt.xlabel('x')
plt.ylabel('y')
plt.xlim(-4, 4)
plt.ylim(-4, 4)

# 插值后的连续颜色图
plt.subplot(1, 2, 2)
mesh = plt.pcolormesh(X, Y, U, shading='auto', cmap='jet')
plt.colorbar(mesh, label='u value')
plt.title('Interpolated Color Map')
plt.xlabel('x')
plt.ylabel('y')
plt.xlim(-4, 4)
plt.ylim(-4, 4)

plt.tight_layout()
plt.show()



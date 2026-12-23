import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap

np.random.seed(1234)

#创建已知数据点（假设我们有200个已知点）
num_known_points = 200
x_known = np.random.uniform(-1, 1, num_known_points)
t_known = np.random.uniform(0, 1, num_known_points)
def f(x,t):
    pass
u_known=f(x_known,t_known)
#创建网格
grid_size=500
x_grid=np.linspace(-1,1,grid_size)
t_grid=np.linspace(0,1,grid_size)
X,T=np.meshgrid(x_grid,t_grid)
#插值
print(x_known.shape)
print(t_known.shape)
print(u_known.shape)
U_grid=griddata((x_known,t_known),u_known,(X,T),method='cubic')
#颜色映射
colors = ["blue", "cyan", "green", "yellow", "red"]
cmap = LinearSegmentedColormap.from_list("custom_cmap", colors, N=256)

#画图
plt.figure(figsize=(12,8))
ax=plt.subplot(111)
img = ax.imshow(
    U_grid, 
    extent=[-1, 1, 0, 1], 
    origin='lower', 
    aspect='auto', 
    cmap=cmap,
    interpolation='bilinear'
)
cbar = plt.colorbar(img, ax=ax)
cbar.set_label('u(x,t) Value', fontsize=12)
plt.title('Burgers Equation Solution: u(x,t)', fontsize=16)
plt.xlabel('x (Spatial Coordinate)', fontsize=12)
plt.ylabel('t (Time)', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.3)
ax.legend(loc='upper right')
plt.tight_layout()
plt.show()
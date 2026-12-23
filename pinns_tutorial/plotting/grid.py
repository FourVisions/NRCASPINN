import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap

# 设置随机种子以确保结果可重现
np.random.seed(42)

# 1. 创建已知数据点（假设我们有200个已知点）
num_known_points = 200

# 生成随机点 (x, t)
x_known = np.random.uniform(-1, 1, num_known_points)
t_known = np.random.uniform(0, 1, num_known_points)

# 定义真实函数（在实际问题中这是未知的）
def true_function(x, t):
    return np.exp(-t) * (np.sin(2 * np.pi * x) + 0.2 * np.cos(4 * np.pi * t * x))

# 生成已知点的函数值（添加一些噪声模拟实际测量）
u_known = true_function(x_known, t_known) + np.random.normal(0, 0.05, num_known_points)

# 2. 创建用于绘图的密集网格
grid_size = 500
x_grid = np.linspace(-1, 1, grid_size)
t_grid = np.linspace(0, 1, grid_size)
X, T = np.meshgrid(x_grid, t_grid)

# 3. 插值填充未知区域
# 使用三次样条插值（可尝试 'linear' 或 'nearest'）
U_grid = griddata((x_known, t_known), u_known, (X, T), method='cubic')

# 4. 创建自定义颜色映射
colors = ["blue", "cyan", "green", "yellow", "red"]
cmap = LinearSegmentedColormap.from_list("custom_cmap", colors, N=256)

# 5. 创建图形和轴
plt.figure(figsize=(12, 8))
ax = plt.subplot(111)

# 6. 绘制插值结果
img = ax.imshow(
    U_grid, 
    extent=[-1, 1, 0, 1], 
    origin='lower', 
    aspect='auto', 
    cmap=cmap,
    interpolation='bilinear'
)

# 7. 添加已知数据点（可选）
ax.scatter(x_known, t_known, c='black', s=10, alpha=0.7, label='Known Points')

# 8. 添加颜色条
cbar = plt.colorbar(img, ax=ax)
cbar.set_label('u(x,t) Value', fontsize=12)

# 9. 添加标题和标签
plt.title('Burgers Equation Solution: u(x,t)', fontsize=16)
plt.xlabel('x (Spatial Coordinate)', fontsize=12)
plt.ylabel('t (Time)', fontsize=12)

# 10. 添加网格
ax.grid(True, linestyle='--', alpha=0.3)

# 11. 添加图例
ax.legend(loc='upper right')

# 12. 显示图形
plt.tight_layout()
plt.show()
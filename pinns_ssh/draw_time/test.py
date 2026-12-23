import numpy as np
import matplotlib.pyplot as plt

# 设置字体为类似 LaTeX 的衬线体
plt.rcParams.update({
    "text.usetex": False,  # 如果你电脑安装了 LaTeX，可以设为 True 获得完美效果
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 14,
    "font.size": 12,
    "legend.fontsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# 1. 模拟生成数据
x = np.linspace(-4, 4, 100)
t_values = [-0.83, 0.00, 0.83]

def true_function(x, t):
    # 模拟一个波动的函数
    return 0.2 * x - 0.6 * np.sin(1.5 * x) + t

# 2. 创建画布，1行3列
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

lines = [] # 用于收集图例句柄

for i, t in enumerate(t_values):
    ax = axes[i]
    
    # 计算真实值和预测值（加一点点噪声模拟预测）
    v_true = true_function(x, t)
    v_pred = v_true + 0.02 * np.random.normal(size=x.shape)
    
    # 绘图：True 线用黑色粗实线，Prediction 用青色（cyan）虚线
    # 将两条线重叠在一起产生“斑马线”效果
    l1, = ax.plot(x, v_true, color='black', linewidth=3, label='True [$v(x,t)$]')
    l2, = ax.plot(x, v_pred, color='c', linestyle='--', linewidth=2, label='Prediction [$v(x,t)$]')
    
    if i == 0:
        lines = [l1, l2]

    # 设置每个子图的标题
    ax.set_title(f'$t = {t:.2f}$', pad=10)
    
    # 设置坐标轴范围
    ax.set_xlim([-4, 4])
    ax.set_ylim([-2, 2])
    
    # 设置刻度
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-2, -1, 0, 1, 2])
    if i == 0:
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_ylabel('$v(x,t)$', fontsize=16)
    
    # 设置 x 轴标签
    ax.set_xlabel('$x$', fontsize=14)

# 3. 调整子图之间的间距
# wspace 是宽度间距
plt.subplots_adjust(wspace=0.3, bottom=0.25)

# 4. 设置全局图例
# loc='upper center' 配合 bbox_to_anchor 可以精确定位在图片下方
fig.legend(handles=lines, 
           labels=['True [$v(x,t)$]', 'Prediction [$v(x,t)$]'],
           loc='lower center', 
           bbox_to_anchor=(0.5, 0.02), 
           ncol=2, 
           frameon=False)

# 保存图片
# plt.savefig("comparison_plot.png", dpi=300, bbox_inches='tight')
plt.show()
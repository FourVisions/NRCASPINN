import matplotlib.pyplot as plt
plt.rc('text', usetex=True)  # 启用 LaTeX 渲染
plt.plot([1, 2, 3], [4, 5, 6])
plt.title(r'Test $y = x^2$')  # LaTeX 公式
plt.show()

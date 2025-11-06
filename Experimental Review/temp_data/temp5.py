'''
去除不符合条件的真实帕累托前言

'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pymoo.indicators.hv import Hypervolume
# data = pd.read_csv('true pareto.csv')
# print(data.head())
# result = data[data['平台利润']>0]
# print(result)
# result.to_csv('true pareto 去除小于零.csv',index=False,encoding='utf-8-sig')
#
data = pd.read_csv(r'E:\User\手机定价\temp_data\true pareto 去除小于零.csv')
y = data[['企业利润', '平台利润', '消费者总效益']]
# 分离目标
y1 = y['企业利润']
y2 = y['平台利润']
y3 = y['消费者总效益']

F = np.array(y)
x = y1
y = y2
z = y3
# 创建图形

print(F)
ref_point = np.array([12000, 8000, 80000])  # max(-popfun, axis=0) + 1e-3  # 动态设置（重要：需确保参考点足够大）
hv = Hypervolume(ref_point=ref_point)
hv_value = hv(F)
print('超体积：', hv_value)
fig = plt.figure(figsize=(15, 9))
ax = fig.add_subplot(111, projection='3d')
# 去除网格线
ax.grid(False)  # 核心代码：设置网格线为关闭状态
# 创建颜色映射

# 添加散点图
sctt = ax.scatter(x, y, z, alpha=0.8, marker='*')  # cmap=my_cmap,
ax.set_title('true Pareto')
# plt.savefig('true Pareto无网格线.png', dpi=1000)
# 显示图形

print(len(x))
plt.show()
'''
2002703381878.1401
1868207946240.6821
'''
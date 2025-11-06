# -*- coding: utf-8 -*-
"""
程序功能：论文复现
论文信息：
An Evolutionary Many-Objective Optimization Algorithm Using Reference-point Based Non-dominated Sorting Approach, Part I: Solving Problems with Box Constraint
作者：(晓风)wangchao
最初建立时间：2019.03.26
最近修改时间：2019.04.01
最小化问题：DTLZ1,DTLZ2,DTLZ3
NSGA3的简单实现
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import uniformpoint,funfun,cal,GO,envselect,IGD,NDsort
import copy
import random
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, KFold
from pymoo.indicators.hv import Hypervolume
random.seed(42)
np.random.seed(42)    # NumPy随机生成器

#
def get_model(normalized_X,y1,y2,y3):
    models = []
    # 决策变量1         K近邻，决策树，SVM
    X_train, X_test, y_train, y_test = train_test_split(normalized_X, y1, test_size=0.2, random_state=42)
    model_KNN = KNeighborsRegressor()
    model_KNN.fit(X_train, y_train)

    model_DT = DecisionTreeRegressor(random_state=42)
    model_DT.fit(X_train, y_train)

    model_SVR = SVR(kernel='rbf', C=100, epsilon=1)
    model_SVR.fit(X_train, y_train)

    models.append([model_KNN, model_DT, model_SVR])

    # 决策变量2      KNN，决策树，多层感知机
    X_train, X_test, y_train, y_test = train_test_split(normalized_X, y2, test_size=0.2, random_state=42)

    model_KNN = KNeighborsRegressor()
    model_KNN.fit(X_train, y_train)

    model_DT = DecisionTreeRegressor(random_state=42)
    model_DT.fit(X_train, y_train)

    # 多层感知机
    model_MLP = MLPRegressor(random_state=1, max_iter=2000, tol=0.1)
    model_MLP.fit(X_train, y_train)
    y_pred = model_MLP.predict(X_test)

    models.append([model_KNN, model_DT, model_MLP])

    # 决策变量3      线性回归，KNN，多层感知机
    X_train, X_test, y_train, y_test = train_test_split(normalized_X, y3, test_size=0.2, random_state=42)
    # 线性回归
    model_LR = LinearRegression()
    model_LR.fit(X_train, y_train)

    # KNN
    model_KNN = KNeighborsRegressor()
    model_KNN.fit(X_train, y_train)

    # 决策树
    model_DT = DecisionTreeRegressor(random_state=42)
    model_DT.fit(X_train, y_train)

    models.append([model_LR,model_KNN,model_DT])
    return models

data = pd.read_csv(r'E:\User\手机定价\data\result_data\test_model_data主机端.csv')
data = data.drop(['耗时'], axis=1)
X = data.drop(['企业利润','平台利润','消费者总效益'], axis=1)
y = data[['企业利润','平台利润','消费者总效益']]
# 分离目标
y1 = y['企业利润']
y2 = y['平台利润']
y3 = y['消费者总效益']
y_total = {
    '企业利润':y1,
    '平台利润':y2,
    '消费者总效益':y3
}
scaler = MinMaxScaler()
normalized_X = scaler.fit_transform(X)
# 划分训练集和测试集
weight = [
    [0.2275, 0.6375, 0.1350],
    [0.2272, 0.7728, 0.0000],
    [0.1090, 0.1059, 0.7581]
]
models = get_model(normalized_X,y1,y2,y3)
def model_y(model_KNN,model_DT,model_RF,weight_y,X):
    # print(X)
    # X = np.array(X).reshape(1,-1)
    result = weight_y[0] * model_KNN.predict(X) + weight_y[1] * model_DT.predict(X) + weight_y[2] * model_RF.predict(X)
    return result


def func1(X):
    result = model_y(models[0][0],models[0][1],models[0][2],weight[0],X)
    return -result

def func2(X):
    result = model_y(models[1][0],models[1][1],models[1][2],weight[1],X)
    return -result

def func3(X):
    result = model_y(models[2][0],models[2][1],models[2][2],weight[2],X)
    return -result

func = [func1,func2,func3]

#参数设置
N_GENERATIONS = 200                                 # 迭代次数
POP_SIZE = 100                                      # 种群大小
D = 7                                # 测试函数选择，目前可供选择DTLZ1,DTLZ2,DTLZ3
M = 3                                               # 目标个数
t1 = 20                                             # 交叉参数t1
t2 = 20                                             # 变异参数t2
pc = 0.7                                              # 交叉概率
pm = 1                                              # 变异概率

###################################################################################################################################################################
#产生一致性的参考点和随机初始化种群
Z,N = uniformpoint(POP_SIZE,M)#生成一致性的参考解   参考点集合和个数

pop = funfun(POP_SIZE)#生成初始种群及其适应度值，真实的PF,自变量个数   N是参考点的个数
popfun = cal(pop,func)#计算适应度函数值

Zmin = np.array(np.min(popfun,0)).reshape(1,M)#求理想点

# 获得状态
Ah_list = []
Dh_list = []
w = np.array([0.164592, 0.353688, 0.481720])
def get_state(popfun):
    # print(popfun.shape)
    # print(y.shape)
    # print(-np.min(-y, axis=0))
    # print(np.min(popfun, axis=0))
    data_norm = (popfun - np.min(-np.array(y), axis=0)) / (np.max(-np.array(y), axis=0) - np.min(-np.array(y), axis=0))            # 标准化标准使用原数据
    scores = np.dot(data_norm, w)
    Ah = np.mean(scores)
    Dh = np.sqrt(sum((scores-Ah)**2))        # 还需检验函数操作的正确性
    print(Ah,Dh)
    Ah_list.append(Ah)
    Dh_list.append(Dh)
    bin_Ah = np.linspace(0.3623225323984677, 0.5819988906064316, num=9)
    bin_Dh = np.linspace(0.6176992725301915, 1.3318290330057898, num=9)
    state = (np.digitize(Ah,bin_Ah),  # 离散为3档
             np.digitize(Dh,bin_Dh)
             )
    return state


# 根据状态更新参数
actions = [
    ('pc+', 'pm-'),   # 增加交叉率，减少变异率
    ('pc+', 'pm+'),   # 增加交叉率，减少变异率
    ('pc-', 'pm+'),   # 减少交叉率，增加变异率
    ('pc-', 'pm-'),  # 减少交叉率，增加变异率
    ('pc+', 'pm0'),   # 仅增加交叉率
    ('pc-', 'pm0'),  # 仅增加交叉率
    ('pc0', 'pm+'),   # 仅增加变异率
    ('pc0', 'pm-'),  # 仅增加变异率
    ('keep',)         # 保持当前参数
]
def update_pmpc(selected_action,pc,pm):
    # 选择当前状态下最大奖励的动作。
    for act in selected_action:
        if 'pc+' in act and pc < 0.9:
            pc += 0.1
        elif 'pc-' in act and pc >0.1:
            pc -= 0.1
        elif 'pm+' in act and pm<0.21:
            pm += 0.02
        elif 'pm-' in act and pm>0.01:
            pm -= 0.02
    return pc,pm
def calculate_reward(fitness,pre_fit):
    # 后代中非支配解的比例
    # nondom_off = len(NDsort(offspring_fitness))
    # nondom_par = len(NDsort(parent_fitness))
    #
    # reward = (nondom_off - nondom_par) / len(offspring_fitness)
    print(fitness,pre_fit)
    reward = 0
    if fitness[0] > pre_fit[0]:
        reward += 1
    if fitness[0] < pre_fit[0]:
        reward -= 1

    if fitness[1] > pre_fit[1]:
        reward += 1
    if fitness[1] < pre_fit[1]:
        reward -= 1
    return reward



# 初始化Q-table
state_space_size = (10, 10)  # 每个状态维度分3档
action_space_size = len(actions)
q_table = np.zeros(state_space_size + (action_space_size,))

# Q-learning超参数
alpha = 0.2   # 学习率
gamma = 0.8   # 折扣因子
epsilon = 0.5 # 探索率
HV_save = []
# 初始交叉率和变异率
pc = 0.5
pm = 0.05
perfit = [0,0]
Max_Ah = 0
Max_Dh = 0
Min_Ah = 100
Min_Dh = 100
#迭代过程

for train in range(20):
    for i in range(N_GENERATIONS):
        print("第{name}次迭代".format(name=i+1))
        current_state = get_state(popfun)
        # 动作选择
        action_idx = np.random.randint(0,len(actions))

        # 探索 并更新pc、pm
        selected_action = actions[action_idx]
        pc,pm = update_pmpc(selected_action, pc, pm)
        #
        matingpool=random.sample(range(N),N)          # 仅仅是为了初始化操作 打乱
        # 更新pm和pc

        off = GO(pop[matingpool,:],t1,t2,pc,pm)#遗传算子,模拟二进制交叉和多项式变异
        offfun = cal(off,func)#计算适应度函数
        mixpop = copy.deepcopy(np.vstack((pop, off)))
        Zmin = np.array(np.min(np.vstack((Zmin,offfun)),0)).reshape(1,M)#更新理想点
        pop = envselect(mixpop,N,Z,Zmin,M,D,func)            # 更新       新的种群
        new_popfun = cal(pop,func)                               # 新的种群适应度

        # 以下
        # 5. 环境选择后计算奖励
        reward = calculate_reward(current_state,perfit)
        # 6. 获取下一状态并更新Q-table
        next_state = get_state(new_popfun)
        q_table[current_state][action_idx] = (1 - alpha) * q_table[current_state][action_idx] + \
                                             alpha * (reward + gamma * np.max(q_table[next_state]))
        popfun = new_popfun
        perfit = current_state

    from pymoo.indicators.hv import Hypervolume
    F = -popfun
    # 假设解集的目标值矩阵为 F (n_samples, n_obj)
    ref_point = np.array([12000, 8000, 90000])  # max(-popfun, axis=0) + 1e-3  # 动态设置（重要：需确保参考点足够大）
    hv = Hypervolume(ref_point=ref_point)
    hv_value = hv(F)
    HV_save.append(hv_value)
    print('超体积：', hv_value)

# 使用Q表
for i in range(N_GENERATIONS):
    print("第{name}次迭代".format(name=i+1))
    current_state = get_state(popfun)
    # 动作选择
    if np.random.rand() < epsilon:
        action_idx = np.random.randint(len(actions))       # 随机选择动作
    else:
        action_idx = np.argmax(q_table[current_state])
    # 探索 并更新pc、pm
    selected_action = actions[action_idx]
    pc,pm = update_pmpc(selected_action, pc, pm)

    matingpool=random.sample(range(N),N)          # 仅仅是为了初始化操作 打乱
    # 更新pm和pc

    off = GO(pop[matingpool,:],t1,t2,pc,pm)#遗传算子,模拟二进制交叉和多项式变异
    offfun = cal(off,func)#计算适应度函数
    mixpop = copy.deepcopy(np.vstack((pop, off)))
    Zmin = np.array(np.min(np.vstack((Zmin,offfun)),0)).reshape(1,M)#更新理想点
    pop = envselect(mixpop,N,Z,Zmin,M,D,func)            # 更新       新的种群
    new_popfun = cal(pop,func)                               # 新的种群适应度

    # 以下

    popfun = new_popfun

# 绘制PF
x = -popfun[:,0]
y = -popfun[:,1]
z = -popfun[:,2]


# score = IGD(popfun,PF)



# 创建图形
fig = plt.figure(figsize=(15, 9))
ax = fig.add_subplot(111, projection='3d')
# 添加网格线

# 创建颜色映射
# my_cmap = plt.get_cmap('hsv')
# 添加散点图
sctt = ax.scatter(x, y, z, alpha=0.8, marker='*')      #  cmap=my_cmap,
# 添加颜色条
# fig.colorbar(sctt, ax=ax, shrink=0.3, aspect=5)
ax.set_title('NSGA-Ⅲ-RL')

plt.show()


print(q_table)
from pymoo.indicators.hv import Hypervolume
F = -popfun
# 假设解集的目标值矩阵为 F (n_samples, n_obj)
ref_point = np.array([12000,  8000 , 90000])# max(-popfun, axis=0) + 1e-3  # 动态设置（重要：需确保参考点足够大）
hv = Hypervolume(ref_point=ref_point)
hv_value = hv(F)
print('超体积：',hv_value)
print(HV_save)

print(max(Ah_list),max(Dh_list))
print(min(Ah_list),min(Dh_list))
'''
422739670394.18176

742557016214.9135
880070886139.8564
766049652114.9631
895595781606.6748
840212138368.2285
815573132288.0413
766919186234.8312
859099830977.5033
876576566168.1991
899815704417.1523
849312723562.6958
839587058611.907
0.5819988906064316 1.3318290330057898
0.3623225323984677 0.6176992725301915

892256847641.9957    0.7 0.1

865486121840.876    0.5,0.05
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import uniformpoint,funfun,cal,GO,envselect,IGD,NDsort
import copy
import random
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, KFold
from pymoo.indicators.hv import Hypervolume
from pymoo.util.ref_dirs import get_reference_directions
# random.seed(1)
# np.random.seed(1)    # NumPy随机生成器


def get_model(normalized_X, y1, y2, y3):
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

    models.append([model_KNN, model_DT, model_MLP])

    # 决策变量3      KNN，决策树，多层感知机
    X_train, X_test, y_train, y_test = train_test_split(normalized_X, y3, test_size=0.2, random_state=42)

    # KNN
    model_KNN = KNeighborsRegressor()
    model_KNN.fit(X_train, y_train)

    # 决策树
    model_DT = DecisionTreeRegressor(random_state=42)
    model_DT.fit(X_train, y_train)

    model_MLP = MLPRegressor(random_state=1, max_iter=2000, tol=0.1)
    model_MLP.fit(X_train, y_train)

    models.append([model_KNN, model_DT, model_MLP])
    return models
data = pd.read_csv(r'E:\User\手机定价\data\result_data\model_data_12000.csv')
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
    [0.1823, 0.6269, 0.1908],
    [0.0816, 0.6107, 0.3077],
    [0.0811, 0.7392, 0.1797]
]
models = get_model(normalized_X,y1,y2,y3)
def model_y(model_KNN,model_DT,model_RF,weight_y,X):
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
t1 = 30                                             # 交叉参数t1
t2 = 20                                             # 变异参数t2
pc = 0.9                                              # 交叉概率
pm = 1/3                                             # 变异概率

###################################################################################################################################################################

save_HV = []
save_IGD = []
Cr_values = np.round(np.linspace(0.4, 0.9, 11), 4)
F_values = np.round(np.linspace(0.01, 0.21, 11), 4)
actions = [
    [float(Cr_values[i]), float(F_values[i])]
    for i in range(11)
]
for action in actions:
    random.seed(1)
    np.random.seed(1)
    pc,pm = action   # s[random.randint(0,10)]
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    Z = ref_dirs
    N = len(Z)
    pop = funfun(POP_SIZE)                 # 生成初始种群及其适应度值，真实的PF,自变量个数   N是参考点的个数
    popfun = cal(pop,func)                 # 计算适应度函数值
    Zmin = np.array(np.min(popfun,0)).reshape(1,M)          #求理想点
    #迭代过程
    for i in range(N_GENERATIONS):
        print("第{name}次迭代".format(name=i+1))
        matingpool=random.sample(range(N),N)                            # 仅仅是为了初始化操作 打乱
        off = GO(pop[matingpool,:],t1,t2,pc,pm)                         #遗传算子,模拟二进制交叉和多项式变异
        # offfun = cal(off,func)                                          #计算适应度函数
        mixpop = copy.deepcopy(np.vstack((pop, off)))          # 合并了子代种群
        text = cal(mixpop, func)
        #
        temp = []
        for p in range(len(text)):
            if text[p][1] > 0:
                temp.append(p)
        print(len(mixpop),text[p][1])
        mixpop = np.delete(mixpop, temp, axis=0)   # 去除不符合的个体
        print(len(mixpop))


        Zmin = np.array(np.min(np.vstack((Zmin,cal(mixpop, func))),0)).reshape(1,M)#更新理想点
        pop = envselect(mixpop,N,Z,Zmin,M,D,func)                       # 更新       新的种群
        print('popsize:',len(pop))
    popfun = cal(pop,func)                                              # 新的种群适应度


    F = -popfun
    ref_point = np.array([12000,  8000 , 80000])
    hv = Hypervolume(ref_point=ref_point)
    hv_value = hv(F)
    print('超体积：',hv_value)
    save_HV.append(hv_value)
    from pymoo.indicators.igd import IGD
    df = pd.read_csv(r'E:\User\Experimental Review\temp_data\true_pareto2.csv')
    pf = np.array(df)
    ind = IGD(pf)
    print("IGD", ind(F))
    save_IGD.append(ind(F))


for i in range(len(save_HV)):
    print('第{name}组：'.format(name = i))
    print('超体积：', save_HV[i])
    print('IGD值：',save_IGD[i])




# 绘制PF
x = -popfun[:,0]
y = -popfun[:,1]
z = -popfun[:,2]
# 创建图形
fig = plt.figure(figsize=(15, 9))
ax = fig.add_subplot(111, projection='3d')
# 添加网格线
ax.grid(True, color='grey', linestyle='-.', linewidth=0.3, alpha=0.2)
# 绘制散点图
sctt = ax.scatter(x, y, z, alpha=0.8, marker='*')      #  cmap=my_cmap,
ax.set_title('NSGA-Ⅲ—base')
plt.show()




'''


random 1
第0组：
超体积： 1557978319401.293
IGD值： 2303.302184967887
第1组：
超体积： 1660917716609.668
IGD值： 1926.488647281691
第2组：
超体积： 1543950378173.9722
IGD值： 3909.118583214944
第3组：
超体积： 1575091374509.6357
IGD值： 2982.730795376594
第4组：
超体积： 1805633358317.1519
IGD值： 1534.9299384310048
第5组：
超体积： 1559901440878.6626
IGD值： 3059.7060613899594
第6组：
超体积： 1770962851570.9783
IGD值： 1506.469010954622
第7组：
超体积： 1694128439689.6733
IGD值： 2889.903365836281
第8组：
超体积： 1753936825062.8635
IGD值： 2005.1166266326422
第9组：
超体积： 1803324998728.9526
IGD值： 1466.8716773347192
第10组：
超体积： 1717557067871.6338
IGD值： 1677.8211241026418


第0组：
超体积： 1557978319401.293
IGD值： 2303.302184967887
第1组：
超体积： 1660917716609.668
IGD值： 1926.488647281691
第2组：
超体积： 1557088922590.5166
IGD值： 3330.434969677177
第3组：
超体积： 1575091374509.6357
IGD值： 2982.730795376594
第4组：
超体积： 1805633358317.1519
IGD值： 1534.9299384310048
第5组：
超体积： 1559901440878.6626
IGD值： 3059.7060613899594
第6组：
超体积： 1770962851570.9783
IGD值： 1506.469010954622
第7组：
超体积： 1694128439689.6733
IGD值： 2889.903365836281
第8组：
超体积： 1753936825062.8635
IGD值： 2005.1166266326422
第9组：
超体积： 1803324998728.9526
IGD值： 1466.8716773347192
第10组：
超体积： 1717557067871.6338
IGD值： 1677.8211241026418
'''
# -*- coding: utf-8 -*-
"""
程序功能：实现MOEAD算法，测试函数为ZDT1,ZDT2,ZDT3,ZDT4,ZDT6,DTLZ1,DTLZ2
说明：遗传算子为模拟二进制交叉和多项式变异
作者：(晓风)
email: 18821709267@163.com 
最初建立时间：2018.10.10
最近修改时间：2018.10.10
参考论文：
MOEA/D: A Multiobjective Evolutionary Algorithm Based on Decomposition
Qingfu Zhang, Senior Member, IEEE, and Hui Li
IEEE TRANSACTIONS ON EVOLUTIONARY COMPUTATION
"""

import numpy as np
import math
import random
import matplotlib.pyplot as plt
import time
from mpl_toolkits.mplot3d import Axes3D
start=time.time()#开始计时
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import uniformpoint,funfun,GO,envselect,IGD,NDsort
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
    # KNN
    model_KNN = KNeighborsRegressor()
    model_KNN.fit(X_train, y_train)
    # 决策树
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
    # 多层感知机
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


def funfun():
    # 初始化 Initialize
    f_num=3                        #目标函数个数
    x_num=7                        #决策变量个数
    x_min = np.zeros((1, x_num))   # 决策变量的最小值
    x_max = np.ones((1, x_num))    # 决策变量的最大值
    zdt1=np.loadtxt('ZDT1.txt')
    PP=zdt1

    return f_num,x_num,x_min,x_max,PP



class Individual():
    def __init__(self,x):
        self.x= x
        x = np.array(x).reshape(1, -1)
        f1 = func[0](x)
        f2 = func[1](x)
        f3 = func[2](x)
        # popfun = np.vstack((f1, f2, f3)).T
        print('f1',f1)
        print('f2',f2)
        print('f3',f3)
        self.f=[f1,f2,f3]

def cal(pop,func):
    # pop = np.array(pop).reshape(1, -1)
    array1 = func[0](pop)
    array2 = func[1](pop)
    array3 = func[2](pop)
    popfun = np.vstack((array1, array2, array3)).T
    return list(popfun)



def initial(N, x_num, x_min, x_max):
    x_min = np.asarray(x_min).flatten()
    x_max = np.asarray(x_max).flatten()
    population = []
    weights = []

    for i in range(N):
        # 初始化染色体
        chromo = [
            x_min[j] + (x_max[j] - x_min[j]) * random.random()
            for j in range(x_num)
        ]
        population.append(Individual(chromo))

        # --- 生成三个目标的权重向量 ---
        # 均匀采样于 3D simplex（lambda1 + lambda2 + lambda3 = 1）
        w = np.random.dirichlet(np.ones(3))
        weights.append(w.tolist())

    return population, weights

# def initial(N,x_num,x_min,x_max):
#     lamda=[]
#     P=[]
#     #种群初始化以及产生lamda
#     for i in range(N):
#         temp=[]
#         chromo=[]
#         for j in range(x_num):
#             app = x_min[0, j] + (x_max[0, j] - x_min[0, j]) * random.random()
#             chromo.append(app)
#         P.append(Individual(chromo))
#
#         # f_num==3
#         temp.append(float(i)/N)
#         temp.append(1.0-float(i)/N)
#         temp.append(1.0-float(N-i-1)/N)         # 计算权重参数
#         lamda.append(temp)
#
#     return P,lamda            # p是种群，  lamda是权重

def look_neighbor(lamda,T):
    if any(len(vec) != len(lamda[0]) for vec in lamda):
        raise ValueError("所有权重向量维度必须一致")
    B=[]
    for i in range(len(lamda)):
        temp=[]
        for j in range(len(lamda)):   # np.sqrt(sum((lamda[i][k] - lamda[j][k])**2 for k in range(len(lamda[i]))))
            distance=np.sqrt((lamda[i][0]-lamda[j][0])**2+(lamda[i][1]-lamda[j][1])**2)   # 修改为三个目标
            temp.append(distance)
        l=np.argsort(temp)
        B.append(l[:T])
    return B

def bestvalue(P):
    best=[]
    print('P:',P)
    for i in range(len(P[0].f)):
        best.append(P[0].f[i])
    for i in range(1,len(P)):
        for j in range(len(P[i].f)):
            if P[i].f[j]<best[j]:
                best[j]=P[i].f[j]
    return best

def cross_mutation(parent1,parent2,f_num,x_num,x_min,x_max,pc,pm,yita1,yita2):
    #模拟二进制交叉和多项式变异
    ###模拟二进制交叉
    off1=parent1
    off2=parent2
    if(random.random()<pc):
        #初始化子代种群
        off1x=[]
        off2x=[]
        #模拟二进制交叉
        for j in range(x_num):
            u1=random.random()
            if(u1<=0.5):
                gama=float((2*u1)**(1/(yita1+1)))
            else:
                gama=float((1/(2*(1-u1)))**(1/(yita1+1)))
            off11=float(0.5*((1-gama)*parent1.x[j]+(1+gama)*parent2.x[j]))
            off22=float(0.5*((1-gama)*parent1.x[j]+(1+gama)*parent2.x[j]))
            #使子代在定义域内
            if (off11>x_max[0,j]):
                off11=x_max[0,j]
            elif (off11<x_min[0,j]):
                off11=x_min[0,j]
            if (off22>x_max[0,j]):
                off22=x_max[0,j]
            elif (off22<x_min[0,j]):
                off22=x_min[0,j]
            off1x.append(off11)
            off2x.append(off22)
        off1=Individual(off1x)
        off2=Individual(off2x)
    #多项式变异
    if (random.random()<pm):
        off1x=[]
        off2x=[]
        for j in range(x_num):
            u2=random.random()
            if (u2<0.5):
                delta=float((2*u2)**(1/(yita2+1))-1)
            else:
                delta=float(1-(2*(1-u2))**(1/(yita2+1)))
            off11=float(off1.x[j]+delta)
            off22=float(off2.x[j]+delta)
            if (off11>x_max[0,j]):
                off11=x_max[0,j]
            elif (off11<x_min[0,j]):
                off11=x_min[0,j]
            if (off22>x_max[0,j]):
                off22=x_max[0,j]
            elif (off22<x_min[0,j]):
                off22=x_min[0,j]
            off1x.append(off11)
            off2x.append(off22)
        off1=Individual(off1x)
        off2=Individual(off2x)
    return off1,off2
            
def dominate(y1,y2):
    less=0#y1的目标函数值小于y2个体的目标函数值数目
    equal=0#y1的目标函数值等于y2个体的目标函数值数目
    greater=0#y1的目标函数值大于y2个体的目标函数值数目
    for i in range(len(y1.f)):
        if y1.f[i]>y2.f[i]:
            greater=greater+1
        elif y1.f[i]==y2.f[i]:
            equal=equal+1
        else:
            less=less+1
    if(greater==0 and equal!=len(y1.f)):
        return True#y1支配y2返回正确
    elif(less==0 and equal!=len(y1.f)):
        return False#y2支配y1返回false
    else:
        return None
#列表版求C_AB
def Dominate(y1,y2):
    less=0#y1的目标函数值小于y2个体的目标函数值数目
    equal=0#y1的目标函数值等于y2个体的目标函数值数目
    greater=0#y1的目标函数值大于y2个体的目标函数值数目
    for i in range(len(y1)):
        if y1[i]>y2.f[i]:
            greater=greater+1
        elif y1[i]==y2.f[i]:
            equal=equal+1
        else:
            less=less+1
    if(greater==0 and equal!=len(y1)):
        return True#y1支配y2返回正确
    elif(less==0 and equal!=len(y1)):
        return False#y2支配y1返回false
    else:
        return None

def Tchebycheff(x,lamb,z):
    temp=[]
    for i in range(len(x.f)):
        temp.append(np.abs(x.f[i]-z[i])*lamb[i])
    return np.max(temp)

def ws(x,lamba):
    temp=0.0
    for i in range(len(x.f)):
        temp=temp+float(x.f[i]*lamda[i])
    return temp

#------------------------------------------------------------------------------       
#------------------------参数输入--------------------------
N=200#种群规模
T=20#领域规模
f_num,x_num,x_min,x_max,PP=funfun()
max_gen=200#最大进化代数
pc=0.9#交叉概率
pm=1/x_num#变异概率
yita1=30#模拟二进制交叉参数2
yita2=20#多项式变异参数5
#------------------------初始条件--------------------------
p,lamda=initial(N,x_num,x_min,x_max)#计算均匀分布的N个权向量以及初始钟群

##计算任意两个权重向量间的欧式距离，查找每个权向量最近的T个权重向量的索引
B=look_neighbor(lamda,T)
##初始化z
z=bestvalue(p)
#------------------------迭代更新--------------------------
gen=1
while(gen<=max_gen):
    for i in range(N):
        ##基因重组，从B(i)中随机选取两个序列k，l
        k=random.randint(0,T-1)
        l=random.randint(0,T-1)
        y1,y2=cross_mutation(p[B[i][k]],p[B[i][l]],f_num,x_num,x_min,x_max,pc,pm,yita1,yita2)
        if dominate(y1,y2):#y1支配y2返回正确
            y=y1
        else:
            y=y2
        ##更新z
        for j in range(len(z)):
            if y.f[j]<z[j]:
                z[j]=y.f[j]
        ##更新领域解
        for j in range(len(B[i])):
            gte_xi=Tchebycheff(p[B[i][j]], lamda[B[i][j]], z)
            gte_y=Tchebycheff(y, lamda[B[i][j]], z)
            #gte_xi=ws(p[B[i][j]], lamda[B[i][j]])
            #gte_y=ws(y, lamda[B[i][j]])
            if (gte_y<=gte_xi):
                p[B[i][j]]=y

    temp = []
    for m in range(len(p)):
        if p[m].f[1] > 0:
            temp.append(m)
    print(len(p), p[m].f[1])
    p = np.delete(p, temp, axis=0)  # 去除不符合的个体
    print(len(p))
    print('p_len:',type(p))
    print('p_len:',type(p[0]))

    print('p_len:',p[0].f)
    print('p_len:',type(p[0].f))
    if gen%10 == 0:
        print("%d gen has completed!\n"%gen)
    gen=gen+1;
end=time.time()
print("循环时间：%2f秒"%(end-start))
#------------------------画图对比--------------------------
x=[]
y=[]
z=[]

# f_num==3:
for i in range(len(p)):
    x.append(-p[i].f[0])
    y.append(-p[i].f[1])
    z.append(-p[i].f[2])

# 创建图形
fig = plt.figure(figsize=(15, 9))
ax = fig.add_subplot(111, projection='3d')
# 添加网格线
ax.grid(True, color='grey', linestyle='-.', linewidth=0.3, alpha=0.2)
# 创建颜色映射
# my_cmap = plt.get_cmap('hsv')
# 添加散点图
sctt = ax.scatter(x, y, z, alpha=0.8, marker='*')      #  cmap=my_cmap,
# 添加颜色条
# fig.colorbar(sctt, ax=ax, shrink=0.3, aspect=5)
ax.set_title('MOEAD')
plt.show()
# 还原x,y,z
popfun  = np.column_stack((x, y, z))

F = np.array(popfun)
from pymoo.indicators.hv import Hypervolume

# 假设解集的目标值矩阵为 F (n_samples, n_obj)
ref_point = np.array([12000,  8000 , 80000])# max(-popfun, axis=0) + 1e-3  # 静态设置（重要：需确保参考点足够大）
hv = Hypervolume(ref_point=ref_point)
hv_value = hv(F)
print('超体积：',hv_value)
print(popfun.shape)
print('size:',len(popfun))
from pymoo.indicators.igd import IGD
df = pd.read_csv(r'E:\User\手机定价\temp_data\true pareto 去除小于零.csv')
pf = np.array(df)
ind = IGD(pf)
print("IGD", ind(F))
# len(F)


# 假设pareto_front是包含帕累托解的二维数组，每行表示一个解
pareto_front = F

# 转换为DataFrame并添加列名（根据目标函数命名）
df = pd.DataFrame(pareto_front, columns=['企业利润', '平台利润','消费者效益'])

# 保存到CSV（不保留索引，UTF-8编码）
df.to_csv('MOEADpareto_front_true500.csv', index=False, encoding='utf-8-sig')


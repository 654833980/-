# parp_ea.py
import numpy as np
import math
import copy
from typing import Callable, Tuple


from utils import uniformpoint,funfun,cal,GO,envselect
import copy
import random
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

from pymoo.util.ref_dirs import get_reference_directions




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


# -------------------------
# Utilities
# -------------------------
def ensure_2d(a):
    arr = np.array(a)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr

def pairwise_angles(X, ref=None):
    # X: (n, m) vectors; return angle matrix between rows (using ref shift if provided)
    if ref is not None:
        X = X - ref[np.newaxis, :]
    # normalize
    norms = np.linalg.norm(X, axis=1)
    n = X.shape[0]
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            ni = norms[i]; nj = norms[j]
            if ni == 0 or nj == 0:
                ang = 0.0
            else:
                cosv = np.clip(np.dot(X[i], X[j]) / (ni * nj), -1.0, 1.0)
                ang = math.acos(cosv)
            A[i,j] = A[j,i] = ang
    return A

def angles_to_vector(X, v):
    # angle between each row in X and vector v
    norms = np.linalg.norm(X, axis=1)
    nv = np.linalg.norm(v)
    out = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if norms[i] == 0 or nv == 0:
            out[i] = 0.0
        else:
            out[i] = math.acos(np.clip(np.dot(X[i], v) / (norms[i] * nv), -1.0, 1.0))
    return out

def asf(x, w, zmin):
    # Achievement Scalarizing Function used for extreme point selection (with tiny eps)
    eps = 1e-6
    # f' = f - zmin already expected
    vals = np.maximum((x - zmin) / (np.where(w == 0, eps, w)))
    return np.max(vals)

# -------------------------
# Genetic operators: SBX and Polynomial Mutation
# -------------------------
def sbx_crossover(parent1, parent2, pc=1.0, eta_c=30):
    n = parent1.size
    if np.random.rand() > pc:
        return parent1.copy(), parent2.copy()
    child1 = parent1.copy()
    child2 = parent2.copy()
    for i in range(n):
        if np.random.rand() <= 0.5:
            if abs(parent1[i] - parent2[i]) > 1e-14:
                x1 = min(parent1[i], parent2[i])
                x2 = max(parent1[i], parent2[i])
                rand = np.random.rand()
                beta = 1.0 + (2.0 * (x1 - 0.0) / (x2 - x1))  # but no bounds here; assume [0,1] decision space for simplicity
                # Use standard SBX (assuming bounds [0,1]). Simpler robust implementation:
                u = rand
                if u <= 0.5:
                    bq = (2*u)**(1.0/(eta_c+1.0))
                else:
                    bq = (1.0/(2*(1.0-u)))**(1.0/(eta_c+1.0))
                child1[i] = 0.5*((1+bq)*parent1[i] + (1-bq)*parent2[i])
                child2[i] = 0.5*((1-bq)*parent1[i] + (1+bq)*parent2[i])
            else:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
        else:
            child1[i] = parent1[i]
            child2[i] = parent2[i]
    return child1, child2

def polynomial_mutation(child, pm, eta_m=20, lower=0.0, upper=1.0):
    # assumes decision variables within [lower, upper]
    n = child.size
    for i in range(n):
        if np.random.rand() < pm:
            x = child[i]
            delta1 = (x - lower) / (upper - lower)
            delta2 = (upper - x) / (upper - lower)
            rand = np.random.rand()
            mut_pow = 1.0 / (eta_m + 1.0)
            if rand < 0.5:
                xy = 1.0 - delta1
                val = 2.0*rand + (1.0 - 2.0*rand)*(xy**(eta_m+1))
                deltaq = val**mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0*(1.0 - rand) + 2.0*(rand - 0.5)*(xy**(eta_m+1))
                deltaq = 1.0 - val**mut_pow
            x = x + deltaq*(upper - lower)
            x = np.clip(x, lower, upper)
            child[i] = x
    return child

# -------------------------
# Dominance checking
# -------------------------
def nondominated_sort(F):
    # F: (n, m) objective matrix to minimize
    n = F.shape[0]
    dominated = np.zeros(n, dtype=bool)
    S = []
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                dominated[i] = True
                break
    Snd = np.where(~dominated)[0].tolist()
    Sd = np.where(dominated)[0].tolist()
    return Snd, Sd

# -------------------------
# PaRP/EA core functions
# -------------------------
class PaRP_EA:
    def __init__(self, problem,
                 pop_size=100,
                 pc=0.9, eta_c=30, eta_m=20,
                 max_gens=200,
                 lower=0.0, upper=1.0,
                 constraint_handling=False):
        """
        problem: object with attributes:
           - n_var: number of decision variables
           - n_obj: number of objectives
           - evaluate(X): X (k, n_var) -> returns objectives (k, n_obj) and optional CV (k,) if constraints
        """
        self.problem = problem
        self.N = pop_size
        self.pc = pc
        self.eta_c = eta_c
        self.eta_m = eta_m
        self.max_evals = max_gens
        self.lower = lower
        self.upper = upper
        self.constraint_handling = constraint_handling

    def initialize(self):
        P_dec = np.random.uniform(self.lower, self.upper, size=(self.N, self.problem.n_var))         # 初始化
        P_obj, P_cv = self.problem.evaluate(P_dec)                                                   # 获得初始化个体/种群的适应度
        return P_dec, P_obj, P_cv

    def normalize_population(self, Q_obj):     # 种群Q的标准化 合并后的
        # Q_obj: (pop, m)
        # 1) zmin
        zmin = np.min(Q_obj, axis=0)             #　每个目标的最小值
        fprime = Q_obj - zmin[np.newaxis, :]
        m = Q_obj.shape[1]
        # find extreme points via ASF for axis directions
        extremes = np.zeros((m, m))
        eps = 1e-6
        for i in range(m):
            w = np.zeros(m)
            w[i] = 1.0
            w = np.where(w == 0, eps, w)
            # ASF values for each solution
            asf_vals = np.max(fprime / w, axis=1)
            idx = np.argmin(asf_vals)
            extremes[i, :] = Q_obj[idx, :]
        # construct intercepts by solving extremes matrix -> hyperplane
        # Following NSGA-III: compute intercepts a by solving extremes - zmin = A * coeff where sum = 1; simplified:
        try:
            # transform extremes minus zmin
            M = extremes - zmin[np.newaxis, :]
            # Solve M * x = 1 (vector of ones) for x, and compute intercepts a = 1 / x
            ones = np.ones(m)
            # if singular, fallback to max values
            sol = np.linalg.solve(M, ones)
            a = 1.0 / sol
            # if any non-positive or nan, fallback to max
            if np.any(np.isnan(a)) or np.any(a <= 0):
                raise np.linalg.LinAlgError()
        except Exception:
            a = np.max(Q_obj - zmin[np.newaxis, :], axis=0)
            a[a == 0] = 1.0
        # normalize each objective by ai
        fnorm = fprime / a[np.newaxis, :]
        return fnorm, zmin, a

    # def estimate_shape_and_ref(self, Snd_objs_norm):        # 形状评价
    #     # Snd_objs_norm: normalized non-dominated objective vectors (k, m)
    #     m = Snd_objs_norm.shape[1]
    #     v = np.ones(m)
    #     # compute angles between each nondominated solution and v
    #     angles = angles_to_vector(Snd_objs_norm, v)
    #     # pick m closest (smallest angles) solutions
    #     idx_sorted = np.argsort(angles)
    #     pick = idx_sorted[:min(m, len(idx_sorted))]
    #     d = np.mean(np.linalg.norm(Snd_objs_norm[pick], axis=1))
    #     d_perp = 1.0 / math.sqrt(m)
    #     q = d / d_perp  # = d * sqrt(m)
    #     # shape thresholds like paper
    #     if q < 0.9:
    #         shape = 'convex'
    #     elif q > 1.1:
    #         shape = 'concave'
    #     else:
    #         shape = 'linear'
    #     # reference point in normalized space: ideal z* = 0-vector ; nadir = (1,...,1)
    #     if shape == 'convex':
    #         ref = np.ones(m)
    #     else:
    #         ref = np.zeros(m)
    #     return shape, ref, q

    def estimate_shape_and_ref(self, Snd_objs_norm):
        """
        Estimate Pareto front shape (convex/linear/concave)
        and adapt reference point accordingly (per paper definition).
        """
        m = Snd_objs_norm.shape[1]
        v = np.ones(m)
        # Compute q ratio
        angles = angles_to_vector(Snd_objs_norm, v)
        idx_sorted = np.argsort(angles)
        pick = idx_sorted[:min(m, len(idx_sorted))]
        d = np.mean(np.linalg.norm(Snd_objs_norm[pick], axis=1))
        d_perp = 1.0 / math.sqrt(m)
        q = d / d_perp

        # Shape classification
        if q < 0.9:
            shape = 'convex'
        elif q > 1.1:
            shape = 'concave'
        else:
            shape = 'linear'

        # δ controls how far the reference point is shifted
        # delta = 0.1
        delta = 0.1 + 0.05 * np.random.randn()  # 随代略微扰动

        # Set reference point according to shape (per paper)
        if shape == 'convex':
            # r outside [0,1]^m (nadir-extended)
            ref = (1.0 + delta) * np.ones(m)
        elif shape == 'linear':
            # r at middle point
            ref = 0.5 * np.ones(m)
        else:  # concave
            # r inside [0,1]^m (toward ideal point)
            ref = -delta * np.ones(m)

        return shape, ref, q



    def fitness_values(self, objs_norm, ref, shape):
        # objs_norm: (k, m); ref: (m,)
        if shape == 'linear':
            return np.sum(objs_norm, axis=1)
        elif shape == 'concave':
            # Euclidean distance to ideal (ref assumed zeros)
            diff = objs_norm - ref[np.newaxis, :]
            return np.linalg.norm(diff, axis=1)
        else:  # convex
            diff = objs_norm - ref[np.newaxis, :]
            # maximize distance to nadir -> minimize reciprocal of distance
            dist = np.linalg.norm(diff, axis=1)
            # avoid div by zero
            return 1.0 / (dist + 1e-12)

    def classification_by_hypercube(self, Snd_objs_norm_idx, Q_objs_norm):
        # returns indices inside (S_plus) and outside (S_minus) hypercube [0,1]^m for given non-dominated indices
        inside = []
        outside = []
        for idx in Snd_objs_norm_idx:
            v = Q_objs_norm[idx]
            if np.all(v >= 0.0) and np.all(v <= 1.0):
                inside.append(idx)
            else:
                outside.append(idx)
        return inside, outside

    def select_one_by_one(self, S_plus_idx, S_minus_idx, Q_objs_norm, fitness_vals, N):
        # Algorithm 3 logic
        P_idx = []
        m = Q_objs_norm.shape[1]
        # first add m extreme solutions: we assume the extremes are present in S_plus; find them by ASF along axes
        # For simplicity, choose m solutions with minimal ASF per axis with axis-direction w as unit vectors
        # compute extremes indices within S_plus
        if len(S_plus_idx) == 0:
            return P_idx
        Splus_matrix = Q_objs_norm[np.array(S_plus_idx)]
        zmin_guess = np.min(Q_objs_norm, axis=0)  # local
        extremes_idx_local = []
        eps = 1e-6
        for i in range(m):
            w = np.zeros(m)
            w[i] = 1.0
            w = np.where(w == 0, eps, w)
            asf_vals = np.max((Splus_matrix - zmin_guess[np.newaxis, :]) / w[np.newaxis, :], axis=1)
            min_local = np.argmin(asf_vals)
            extremes_idx_local.append(S_plus_idx[min_local])
        # ensure uniqueness
        extremes_idx = []
        for idx in extremes_idx_local:
            if idx not in extremes_idx:
                extremes_idx.append(idx)
        # add extremes
        for e in extremes_idx:
            if e in S_plus_idx:
                P_idx.append(e)
                S_plus_idx.remove(e)
        # now decide remove_one_by_one or add_one_by_one based on S_minus existence
        if len(S_minus_idx) > 0:
            # remove_one_by_one: while len(P)+len(S_plus) > N, find pair with minimum angle among S_plus, remove worse (by fitness)
            while len(P_idx) + len(S_plus_idx) > N:
                if len(S_plus_idx) <= 1:
                    break
                mat = Q_objs_norm[np.array(S_plus_idx)]
                # compute pairwise angles
                A = pairwise_angles(mat, ref=None)
                # find minimum non-zero angle pair
                i,j = np.unravel_index(np.argmin(np.where(np.eye(A.shape[0],dtype=bool), np.inf, A)), A.shape)
                idx_i = S_plus_idx[i]; idx_j = S_plus_idx[j]
                # remove one with worse fitness (higher since fitness is to minimize)
                if fitness_vals[np.where(Q_index_map==idx_i)[0][0]] >= fitness_vals[np.where(Q_index_map==idx_j)[0][0]]:
                    remove_idx = idx_i
                else:
                    remove_idx = idx_j
                if remove_idx in S_plus_idx:
                    S_plus_idx.remove(remove_idx)
            P_idx.extend(S_plus_idx)
        else:
            # add_one_by_one: iteratively add solution with maximum angle to P
            P_mat = Q_objs_norm[np.array(P_idx)] if len(P_idx) > 0 else None
            remaining = S_plus_idx.copy()
            while len(P_idx) < N and len(remaining) > 0:
                if len(P_idx) == 0:
                    # choose the solution that maximizes sum of pairwise angles to others (diverse)
                    mat = Q_objs_norm[np.array(remaining)]
                    sum_angles = np.sum(pairwise_angles(mat), axis=1)
                    pick_local = np.argmax(sum_angles)
                    pick = remaining.pop(pick_local)
                    P_idx.append(pick)
                else:
                    # compute angle between each remaining and existing P
                    mat_rem = Q_objs_norm[np.array(remaining)]
                    mat_p = Q_objs_norm[np.array(P_idx)]
                    best_idx = None; best_angle = -1
                    for i_r, r in enumerate(mat_rem):
                        # angle to population: take min angle to any in P, we want the one maximizing that min
                        mins = []
                        for p in mat_p:
                            ni = np.linalg.norm(r); nj = np.linalg.norm(p)
                            if ni == 0 or nj == 0:
                                ang = 0.0
                            else:
                                ang = math.acos(np.clip(np.dot(r, p) / (ni*nj), -1.0, 1.0))
                            mins.append(ang)
                        min_ang = min(mins)
                        if min_ang > best_angle:
                            best_angle = min_ang
                            best_idx = i_r
                    pick = remaining.pop(best_idx)
                    P_idx.append(pick)
            # if still not filled, add arbitrarily
            while len(P_idx) < N and len(remaining) > 0:
                P_idx.append(remaining.pop(0))
        return P_idx

    def environmental_selection(self, Q_dec, Q_obj, Q_cv=None):
        # Q_dec: (2N, n_var), Q_obj: (2N, m)
        pop = Q_obj.shape[0]
        # normalize
        Q_objs_norm, zmin, a = self.normalize_population(Q_obj)
        # classify by dominance
        Snd_idx, Sd_idx = nondominated_sort(Q_obj)
        # estimate shape and ref using nondominated normalized
        if len(Snd_idx) == 0:
            # degenerate: keep best by sum
            idx_sorted = np.argsort(np.sum(Q_obj, axis=1))
            keep = idx_sorted[:self.N].tolist()
            return Q_dec[keep], Q_obj[keep], (None if Q_cv is None else Q_cv[keep])
        Snd_norm = Q_objs_norm[np.array(Snd_idx)]
        shape, ref, q = self.estimate_shape_and_ref(Snd_norm)
        # fitness values for all individuals (for selection among S+ and Sd)
        fitness_all = self.fitness_values(Q_objs_norm, ref, shape)
        # set reference point r with normalized coordinates (paper uses ideal=O, nadir=I)
        # classification by hypercube for nondominated solutions
        S_plus_idx, S_minus_idx = self.classification_by_hypercube(Snd_idx, Q_objs_norm)
        P_indices = []
        if len(Snd_idx) <= self.N:
            # add all nondominated, then fill with best from Sd by fitness
            P_indices = Snd_idx.copy()
            # fill
            remaining = [i for i in range(Q_obj.shape[0]) if i not in P_indices]
            # sort remaining by fitness (smaller better)
            rem_sorted = sorted(remaining, key=lambda x: fitness_all[x])
            to_add = rem_sorted[:(self.N - len(P_indices))]
            P_indices.extend(to_add)
        else:
            # if |S+| > N:
            if len(S_plus_idx) > self.N:
                # selection from S+
                # convert to local lists for manipulation
                Splus = S_plus_idx.copy()
                Sminus = S_minus_idx.copy()
                # For mapping fitness indexing, create map Q_index_map used in select_one_by_one
                global Q_index_map
                Q_index_map = np.array(list(range(Q_obj.shape[0])))
                # pass necessary matrices
                # compute fitness array for S_plus indices
                # compute indices selected by selection routine
                # We use a slightly simpler implement of Algorithm 3:
                # add m extreme solutions then remove_one_by_one or add_one_by_one
                P_sel = []
                # Find m extreme (indices) within Splus
                m = Q_obj.shape[1]
                Splus_mat = Q_objs_norm[np.array(Splus)]
                zmin_guess = np.min(Q_objs_norm, axis=0)
                extremes_idx_local = []
                eps = 1e-6
                for i in range(m):
                    w = np.zeros(m)
                    w[i] = 1.0
                    w = np.where(w == 0, eps, w)
                    asf_vals = np.max((Splus_mat - zmin_guess[np.newaxis, :]) / w[np.newaxis, :], axis=1)
                    min_local = np.argmin(asf_vals)
                    extremes_idx_local.append(Splus[min_local])
                extremes_idx = []
                for idx in extremes_idx_local:
                    if idx not in extremes_idx:
                        extremes_idx.append(idx)
                # add extremes
                for e in extremes_idx:
                    if e in Splus:
                        P_sel.append(e)
                        Splus.remove(e)
                # decide remove/add
                if len(Sminus) > 0:
                    # remove_one_by_one
                    while len(P_sel) + len(Splus) > self.N:
                        if len(Splus) <= 1: break
                        mat = Q_objs_norm[np.array(Splus)]
                        A = pairwise_angles(mat, ref=None)
                        # find minimum angle pair
                        # mask diag
                        np.fill_diagonal(A, np.inf)
                        i_min, j_min = np.unravel_index(np.argmin(A), A.shape)
                        idx_i, idx_j = Splus[i_min], Splus[j_min]
                        # remove worse fitness (higher)
                        if fitness_all[idx_i] >= fitness_all[idx_j]:
                            remove_idx = idx_i
                        else:
                            remove_idx = idx_j
                        if remove_idx in Splus:
                            Splus.remove(remove_idx)
                    P_sel.extend(Splus)
                else:
                    # add_one_by_one
                    while len(P_sel) < self.N and len(Splus) > 0:
                        if len(P_sel) == 0:
                            # choose the solution that maximizes sum of pairwise angles to others
                            mat = Q_objs_norm[np.array(Splus)]
                            sums = np.sum(pairwise_angles(mat), axis=1)
                            pick_local = np.argmax(sums)
                            pick = Splus.pop(pick_local)
                            P_sel.append(pick)
                        else:
                            mat_rem = Q_objs_norm[np.array(Splus)]
                            mat_p = Q_objs_norm[np.array(P_sel)]
                            best_idx = None; best_val = -1
                            for i_r, r in enumerate(mat_rem):
                                # minimum angle to P
                                mins = []
                                for p in mat_p:
                                    ni = np.linalg.norm(r); nj = np.linalg.norm(p)
                                    if ni == 0 or nj == 0:
                                        ang = 0.0
                                    else:
                                        ang = math.acos(np.clip(np.dot(r, p) / (ni*nj), -1.0, 1.0))
                                    mins.append(ang)
                                min_ang = min(mins)
                                if min_ang > best_val:
                                    best_val = min_ang
                                    best_idx = i_r
                            pick = Splus.pop(best_idx)
                            P_sel.append(pick)
                    # fill if needed
                    while len(P_sel) < self.N and len(Splus) > 0:
                        P_sel.append(Splus.pop(0))
                P_indices = P_sel
            else:
                # |S+| <= N: add all S+, then fill with best from S- by fitness
                P_indices = S_plus_idx.copy()
                need = self.N - len(P_indices)
                # among S- (nondominated outside hypercube) pick best by fitness
                if len(S_minus_idx) > 0:
                    sorted_minus = sorted(S_minus_idx, key=lambda x: fitness_all[x])
                    P_indices.extend(sorted_minus[:need])
                else:
                    # fallback: fill from dominated pool Sd_idx by fitness
                    sorted_sd = sorted([i for i in range(Q_obj.shape[0]) if i not in P_indices], key=lambda x: fitness_all[x])
                    P_indices.extend(sorted_sd[:need])
        # finalize selected population
        P_indices = list(dict.fromkeys(P_indices))  # unique & preserve order
        if len(P_indices) < self.N:
            # fill with best remaining by fitness
            remaining = [i for i in range(Q_obj.shape[0]) if i not in P_indices]
            remaining_sorted = sorted(remaining, key=lambda x: fitness_all[x])
            for r in remaining_sorted:
                if len(P_indices) >= self.N: break
                P_indices.append(r)
        # return decs, objs, cvs
        P_dec = Q_dec[P_indices]
        P_obj = Q_obj[P_indices]
        P_cv = None if Q_cv is None else Q_cv[P_indices]
        return P_dec, P_obj, P_cv

    def run(self):
        # main loop
        P_dec, P_obj, P_cv = self.initialize()
        evals = 0   #+= P_dec.shape[0]
        print(evals,P_dec.shape[0])
        while evals < self.max_evals:
            # mating: random pairing then SBX + PM
            parents_idx = np.random.choice(self.N, size=self.N, replace=True)
            off_dec = []
            for i in range(0, self.N, 2):
                p1 = P_dec[parents_idx[i]]
                p2 = P_dec[parents_idx[i+1]]
                c1, c2 = sbx_crossover(p1, p2, pc=self.pc, eta_c=self.eta_c)
                pm = 1.0 / self.problem.n_var
                c1 = polynomial_mutation(c1, pm, eta_m=self.eta_m, lower=self.lower, upper=self.upper)
                c2 = polynomial_mutation(c2, pm, eta_m=self.eta_m, lower=self.lower, upper=self.upper)
                off_dec.append(c1); off_dec.append(c2)
            Pp_dec = np.array(off_dec)[:self.N]
            Pp_obj, Pp_cv = self.problem.evaluate(Pp_dec)
            evals += 1                    # Pp_dec.shape[0]
            # union
            Q_dec = np.vstack([P_dec, Pp_dec])
            Q_obj = np.vstack([P_obj, Pp_obj])
            Q_cv = None if (P_cv is None and Pp_cv is None) else np.hstack([np.zeros(P_dec.shape[0]) if P_cv is None else P_cv, np.zeros(Pp_dec.shape[0]) if Pp_cv is None else Pp_cv])
            # 不符合个体的筛选。

            # environmental selection
            P_dec, P_obj, P_cv = self.environmental_selection(Q_dec, Q_obj, Q_cv)
            # show progress optionally
            print(f"Evals: {evals}/{self.max_evals}, best sum: {np.min(np.sum(P_obj,axis=1)):.4e}")
        return P_dec, P_obj, P_cv

# -------------------------
# Example Problem (DTLZ2-like placeholder)
# -------------------------
class ExampleProblem:
    def __init__(self, n_var=12, n_obj=3):
        self.n_var = n_var
        self.n_obj = n_obj
    def evaluate(self, X):
        # simple sphere-like multi-objective mapping for testing (not DTLZ exact)
        X = ensure_2d(X)
        n, _ = X.shape
        # demo: map first (n_obj-1) vars to angles like DTLZ2
        m = self.n_obj
        objs = np.zeros((n, m))

        objs[:, 0] = func1(X)  # 第一个目标 - 批量计算
        objs[:, 1] = func2(X)  # 第二个目标 - 批量计算
        objs[:, 2] = func3(X)  # 第三个目标 - 批量计算


        # no constraints: return None or zeros
        cv = None
        return objs, cv


def show_result(P_obj):
    x = -P_obj[:, 0]
    y = -P_obj[:, 1]
    z = -P_obj[:, 2]

    # score = IGD(popfun,PF)

    print(len(x))
    print(len(P_obj))
    # 创建图形
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(111, projection='3d')
    # 添加网格线
    ax.grid(True, color='grey', linestyle='-.', linewidth=0.3, alpha=0.2)
    # 创建颜色映射
    # my_cmap = plt.get_cmap('hsv')
    # 添加散点图
    sctt = ax.scatter(x, y, z, alpha=0.8, marker='*')  # cmap=my_cmap,
    # 添加颜色条
    # fig.colorbar(sctt, ax=ax, shrink=0.3, aspect=5)
    ax.set_title('NSGA-Ⅲ—base')
    plt.show()
    F = -P_obj

    from pymoo.indicators.hv import Hypervolume

    # 假设解集的目标值矩阵为 F (n_samples, n_obj)
    ref_point = np.array([12000, 8000, 80000])  # max(-popfun, axis=0) + 1e-3  # 动态设置（重要：需确保参考点足够大）
    hv = Hypervolume(ref_point=ref_point)
    hv_value = hv(F)
    print('超体积：', hv_value)
    print(P_obj.shape)
    print('size:', len(P_obj))
    from pymoo.indicators.igd import IGD
    df = pd.read_csv(r'E:\User\Experimental Review\temp_data\true_pareto10.28.csv')
    pf = np.array(df)
    ind = IGD(pf)
    print("IGD", ind(F))
    # 定义两个变量

    # 保存到文本文件
    with open('data.txt', 'w', encoding='utf-8') as f:
        f.write(f"姓名: {ind(F)}\n")
        f.write(f"年龄: {hv_value}\n")
    return hv_value,ind(F)
    # # 从文件读取
    # with open('data.txt', 'r', encoding='utf-8') as f:
    #     content = f.read()
    #     print(content)
    # # len(F)


# -------------------------
# main example
# -------------------------
def main():
    save_HV = []
    save_IGD = []
    for seed in range(11):

        random.seed(seed)
        np.random.seed(seed)  # NumPy随机生成器
        problem = ExampleProblem(n_var=7, n_obj=3)
        # match paper population sizes roughly; choose N as in paper smallest multiple of 4 greater than weight vectors
        N = 200  # example for 5 objectives, as in paper
        parp = PaRP_EA(problem, pop_size=N, max_gens=200)
        P_dec, P_obj, _ = parp.run()
        print('seed:',seed)
        hv,igd = show_result(P_obj)
        save_HV.append(hv)
        save_IGD.append(igd)
        print("Final population objectives shape:", P_obj.shape)
        print("Sample objectives (first 5):\n", P_obj[:5])
    for i in range(len(save_HV)):
        print('第{name}组：'.format(name = i))
        print('超体积：', save_HV[i])
        print('IGD值：',save_IGD[i])
if __name__ == "__main__":
    main()


'''
seed=432
超体积： 1567408716226.0708
IGD 2270.94965027718
seed = 1
超体积： 1612399849816.0098
IGD 2237.8090580846356

超体积： 1714946235284.8323
IGD 2368.1555873402194
seed=2
超体积： 1646089629869.205
IGD 2616.8644474470802

seed=3：
超体积： 1712227531387.852
IGD值： 2928.1433265488527
seed=4：
超体积： 1576486463933.3684
IGD值： 2055.4722758949792
seed=5：
超体积： 1764015033667.8848
IGD值： 2761.9273687884493
seed=6：
超体积： 1567700165578.4224
IGD值： 2282.7510851785214
seed=7：
超体积： 1843589549682.6694
IGD值： 2742.9739860458294

seed=8：
超体积： 1764015033667.8848
IGD值： 2761.9273687884493
seed=9：
超体积： 1567700165578.4224
IGD值： 2282.7510851785214
seed=10：
超体积： 1843589549682.6694
IGD值： 2742.9739860458294

进程已结束,退出代码0

第0组：
超体积： 1673707558956.4265
IGD值： 3216.715886674306
第1组：
超体积： 1714220352258.2837
IGD值： 2762.3070674165874
第2组：
超体积： 1729970275261.6035
IGD值： 3141.2862508691437
第3组：
超体积： 1717531416578.967
IGD值： 2752.2247822577024
第4组：
超体积： 1630636078416.0479
IGD值： 2171.2880444161847
第5组：
超体积： 1882091794494.2266
IGD值： 2311.944738695389
第6组：
超体积： 1619905283963.979
IGD值： 2046.0754449127637
第7组：
超体积： 1741185854362.0752
IGD值： 2861.8900155884767
第8组：
超体积： 1808628721701.046
IGD值： 2935.40984484539
第9组：
超体积： 1717087357223.4897
IGD值： 2225.328223488829
第10组：
超体积： 1745385451403.6172
IGD值： 2927.563013009454

进程已结束,退出代码0


'''
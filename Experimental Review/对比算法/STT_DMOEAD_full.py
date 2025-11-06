# moeadd_aws.py
# Full Python implementation of MOEA/D-AWS (paper: "A MOEA/D with adaptive weight subspace ...", InfoSci 2024)
# Includes: MOEAD_AWS class, DTLZ2 problem class, runnable example.
# Dependencies: numpy
import numpy as np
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
# Helper functions
# -------------------------
def is_dominated(a, b):                       # 是否支配
    # check if a is dominated by b (objectives assumed to be minimized)
    return np.all(b <= a) and np.any(b < a)

def nondominated_sort(F, X=None):             # 非支配排序
    # return indices of nondominated points (Pareto front) from F (array n x m)
    n = F.shape[0]
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        comp = np.any(F < F[i], axis=1) | np.any(F > F[i], axis=1)  # trivial boolean
        # check if any j dominates i
        dominated_by_any = np.any(np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1))
        # but above is global; we need pairwise
    # simpler: pairwise loops (safe for moderate N)
    is_nd[:] = True
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                is_nd[i] = False
                break
    idx = np.where(is_nd)[0]
    if X is None:
        return idx
    else:
        return idx, X[idx]

def normalize_objectives(Obj):                    # 标准化过程
    # min-max normalization per objective (returns normalized Obj)
    # if constant objective range -> map to 0
    lo = Obj.min(axis=0)
    hi = Obj.max(axis=0)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return (Obj - lo) / rng

# -------------------------
# Problem template: DTLZ2 (example)
# -------------------------
class DTLZ2:
    def __init__(self, n_var=12, n_obj=3):
        self.n_var = n_var
        self.n_obj = n_obj
        self.lower = np.zeros(self.n_var)
        self.upper = np.ones(self.n_var)
        self.name = f"DTLZ2_{self.n_obj}obj"

    def initialize(self, pop_size):
        return np.random.uniform(self.lower, self.upper, (pop_size, self.n_var))

    # def evaluate(self, X):
    #     # X: (n_samples, n_var) or (n_var,) -> returns (n_samples, n_obj)
    #     X = np.atleast_2d(X)
    #     n = X.shape[0]
    #     k = self.n_var - self.n_obj + 1
    #     g = np.sum((X[:, self.n_var - k:] - 0.5) ** 2, axis=1)
    #     F = np.zeros((n, self.n_obj))
    #     for i in range(self.n_obj):
    #         val = 1.0 + g
    #         for j in range(self.n_obj - i - 1):
    #             val = val * np.cos(0.5 * np.pi * X[:, j])
    #         if i > 0:
    #             val = val * np.sin(0.5 * np.pi * X[:, self.n_obj - i - 1])
    #         F[:, i] = val
    #     return F
    def evaluate(self, X):
        # simple sphere-like multi-objective mapping for testing (not DTLZ exact)
        X = np.atleast_2d(X)
        n, _ = X.shape
        m = self.n_obj
        objs = np.zeros((n, m))

        objs[:, 0] = func1(X)  # 第一个目标 - 批量计算
        objs[:, 1] = func2(X)  # 第二个目标 - 批量计算
        objs[:, 2] = func3(X)  # 第三个目标 - 批量计算



        return objs
    def crossover_mutation(self, p1, p2, eta_c=30, eta_m=20, pc=1.0, pm=None):
        # SBX + PM, returns a single child (as paper's implementation)
        if pm is None:
            pm = 1.0 / self.n_var
        y1 = np.copy(p1)
        y2 = np.copy(p2)
        if np.random.rand() < pc:
            for i in range(self.n_var):
                if np.random.rand() <= 0.5:
                    if abs(y1[i] - y2[i]) > 1e-14:
                        yL = self.lower[i]; yU = self.upper[i]
                        if y1[i] > y2[i]:
                            y1[i], y2[i] = y2[i], y1[i]
                        rand = np.random.rand()
                        beta = 1.0 + (2.0 * (y1[i] - yL) / (y2[i] - y1[i]))
                        alpha = 2.0 - beta ** -(eta_c + 1)
                        if rand <= 1.0 / alpha:
                            betaq = (rand * alpha) ** (1.0 / (eta_c + 1))
                        else:
                            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1))
                        c1 = 0.5 * ((y1[i] + y2[i]) - betaq * (y2[i] - y1[i]))
                        beta = 1.0 + (2.0 * (yU - y2[i]) / (y2[i] - y1[i]))
                        alpha = 2.0 - beta ** -(eta_c + 1)
                        if rand <= 1.0 / alpha:
                            betaq = (rand * alpha) ** (1.0 / (eta_c + 1))
                        else:
                            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1))
                        c2 = 0.5 * ((y1[i] + y2[i]) + betaq * (y2[i] - y1[i]))
                        c1 = np.clip(c1, yL, yU)
                        c2 = np.clip(c2, yL, yU)
                        if np.random.rand() <= 0.5:
                            y1[i], y2[i] = c2, c1
                        else:
                            y1[i], y2[i] = c1, c2
        # polynomial mutation applied to both y1 and y2; return one child at random
        for y in [y1, y2]:
            for i in range(self.n_var):
                if np.random.rand() < pm:
                    yL = self.lower[i]; yU = self.upper[i]
                    delta = (y[i] - yL) / (yU - yL)
                    r = np.random.rand()
                    mut_pow = 1.0 / (eta_m + 1.0)
                    if r < 0.5:
                        xy = 1.0 - delta
                        val = 2.0 * r + (1.0 - 2.0 * r) * (xy ** (eta_m + 1))
                        deltaq = val ** mut_pow - 1.0
                    else:
                        xy = 1.0 - delta
                        val = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * (xy ** (eta_m + 1))
                        deltaq = 1.0 - val ** mut_pow
                    y[i] = y[i] + deltaq * (yU - yL)
                    y[i] = np.clip(y[i], yL, yU)
        # return a single child (paper: one new solution per reproduction)
        return y1 if np.random.rand() < 0.5 else y2

# -------------------------
# MOEA/D-AWS implementation
# -------------------------
class MOEAD_AWS:
    def __init__(self, problem, n_pop=100, max_evals=200, delta=0.9, nr=2, T_ratio=0.1,
                 pw=0.25, k_subspace=None, start=0.2, end=0.9, period=0.05, sim_threshold=0.99,
                 seed=None, verbose=False):
        if seed is not None:
            np.random.seed(seed)
        self.problem = problem
        self.N = n_pop
        self.max_evals = max_evals
        self.delta = delta
        self.nr = nr
        self.T = max(1, int(np.ceil(T_ratio * self.N)))
        self.pw = pw
        self.k = k_subspace or self.problem.n_obj
        self.start = start
        self.end = end
        self.period = period
        self.sim_threshold = sim_threshold
        self.verbose = verbose
        # derived
        self.m = problem.n_obj
        self.d = problem.n_var
        # to store state
        self.W = None
        self.P = None
        self.F = None
        self.z_star = None
        self.B = None
        self.S_old = None
        self.EP = None
        self.gen = 0
        self.evals = 0

    # ---------- initialization ----------
    def ws_transform(self, W):
        W = np.maximum(W, 1e-6)
        inv = 1.0 / W
        return inv / np.sum(inv, axis=1, keepdims=True)

    def initialize(self):
        # generate random weights (UR) and WS transform
        W = np.random.rand(self.N, self.m)
        W /= np.sum(W, axis=1, keepdims=True)
        W = self.ws_transform(W)
        # initial population
        P = self.problem.initialize(self.N)
        F = self.problem.evaluate(P)
        z_star = F.min(axis=0)
        # neighbourhood
        dist = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
        B = np.argsort(dist, axis=1)[:, :self.T]
        # evolution matrix S: N x N initialized to zeros
        S_old = np.zeros((self.N, self.N))
        # EP: nondominated set from P
        nd_idx = nondominated_sort(F)
        EP = P[nd_idx]
        self.W = W; self.P = P; self.F = F; self.z_star = z_star; self.B = B; self.S_old = S_old; self.EP = EP
        # self.evals = self.N
        if self.verbose:
            print(f"[init] N={self.N}, m={self.m}, T={self.T}, initial EP size={len(self.EP)}")

    def g_tchebycheff(self, f_array, w_vec, z_star):
        # f_array: (n_samples, m) or (m,) ; w_vec: (m,)
        f = np.atleast_2d(f_array)
        # element-wise: w * |f - z*|
        vals = np.max(w_vec * np.abs(f - z_star), axis=1)
        return vals  # shape (n_samples,)

    def calc_similarity(self, Snew, Sold):
        diff = np.abs(Snew - Sold)
        zero_count = np.sum(diff <= 1e-3)
        return zero_count / diff.size

    # ---------- EP maintenance (niche pruning when |EP| > 2*N) ----------
    def prune_EP(self, EP_obj, EP_solutions):
        # EP_obj: (k, m), EP_solutions: (k, d)
        k = EP_obj.shape[0]
        max_size = 2 * self.N
        if k <= max_size:
            return EP_obj, EP_solutions
        # normalize objectives before computing distances per paper
        EPn = normalize_objectives(EP_obj)
        # compute pairwise distances
        D = np.linalg.norm(EPn[:, None, :] - EPn[None, :, :], axis=2)
        # compute niche radius r: median of distances to m nearest neighbors per paper
        m = self.m
        nearest = np.sort(D + np.eye(k) * 1e9, axis=1)[:, :m]
        r = np.median(nearest[:, -1])
        r = max(r, 1e-12)
        # compute crowding measure D(p) = 1 - prod_q R(p,q) where R is in [0,1]
        # R(p,q) = d(p,q) / r if d <= r else 1
        R = np.minimum(D / r, 1.0)
        # Avoid self-product: set diag to 1 (so it doesn't zero)
        np.fill_diagonal(R, 1.0)
        crowd = 1.0 - np.prod(R, axis=1)
        # remove the most crowded individuals until size <= max_size
        idx = np.arange(k)
        while len(idx) > max_size:
            # remove index with smallest crowd? paper suggests remove high crowd (D(p) small-> crowded?), D(p)=1-prod R => smaller when crowded-> remove smallest D(p)
            remove_i = np.argmin(crowd[idx])
            idx = np.delete(idx, np.where(idx == idx[remove_i]))
            # recompute crowd on remaining
            if len(idx) > 0:
                D_sub = D[idx][:, idx]
                R_sub = np.minimum(D_sub / r, 1.0)
                np.fill_diagonal(R_sub, 1.0)
                crowd_sub = 1.0 - np.prod(R_sub, axis=1)
                crowd[idx] = crowd_sub
        return EP_obj[idx], EP_solutions[idx]

    # ---------- delete weights (Algorithm 2) ----------
    def delete_weights(self, W, EP_solutions, EP_obj, z_star):
        # compute perpendicular distance d_perp between each EP object and each weight
        # EP_obj: (k, m), W: (N_w, m)
        if EP_obj.shape[0] == 0:
            # nothing in EP -> do not delete
            active_idx = np.arange(W.shape[0])
            inactive_idx = np.array([], dtype=int)
            return active_idx, inactive_idx
        k = EP_obj.shape[0]
        n_w = W.shape[0]
        dist = np.zeros((k, n_w))
        for i in range(k):
            fi = EP_obj[i] - z_star  # vector length m
            for j in range(n_w):
                lam = W[j]
                lam_norm2 = np.dot(lam, lam)
                if lam_norm2 <= 1e-12:
                    proj = 0.0
                else:
                    proj = np.dot(fi, lam) / lam_norm2
                diff = fi - proj * lam
                dist[i, j] = np.linalg.norm(diff)
        # assign each EP solution to closest weight
        assign = np.argmin(dist, axis=1)
        # maintain subspace sizes up to k (self.k)
        U = {j: [] for j in range(n_w)}
        A_temp = []  # temporary archive for overflow
        for idx_sol in range(k):
            j = assign[idx_sol]
            if len(U[j]) < self.k:
                U[j].append(idx_sol)
            else:
                A_temp.append(idx_sol)
        # compute which weights have empty subspace
        empty = np.array([1 if len(U[j]) == 0 else 0 for j in range(n_w)], dtype=int)
        p = empty.sum() / float(n_w)
        # while p > pw, try to reassign from A_temp or expand neighbor subspace
        # per Algorithm 2
        while p > self.pw:
            if len(A_temp) > 0:
                # randomly reassign solutions in A_temp to empty subspaces
                empties = [j for j in range(n_w) if len(U[j]) == 0]
                if not empties:
                    break
                # assign one by one
                np.random.shuffle(A_temp)
                for sol_idx in list(A_temp):
                    if not empties:
                        break
                    j = empties.pop()
                    U[j].append(sol_idx)
                    A_temp.remove(sol_idx)
                empty = np.array([1 if len(U[j]) == 0 else 0 for j in range(n_w)], dtype=int)
                p = empty.sum() / float(n_w)
            else:
                # choose weight j with largest |U(j)| and expand to its neighbors
                sizes = np.array([len(U[j]) for j in range(n_w)])
                jmax = np.argmax(sizes)
                # choose neighbors of jmax from neighborhood B (if available)
                neigh = self.B[jmax] if self.B is not None and jmax < self.B.shape[0] else np.argsort(
                    np.linalg.norm(W - W[jmax], axis=1))[:self.T]
                # expand: for each neighbor, increment its subspace size artificially by moving one index from largest U
                # If no real solution to move, just break to avoid infinite loop
                if sizes[jmax] == 0:
                    break
                # nothing to actually move because U stores indices from EP; to mimic algorithm, just mark neighbors as non-empty
                for nb in neigh:
                    if len(U[nb]) == 0:
                        # assign a fake placeholder (use -1 placeholder)
                        U[nb].append(-1)
                empty = np.array([1 if len(U[j]) == 0 else 0 for j in range(n_w)], dtype=int)
                p = empty.sum() / float(n_w)
                # to avoid infinite loops if pw too small, break
                if p == 0 or np.all(sizes == sizes[0]):
                    break
        # now remove weights with empty subspace (real ones)
        inactive_idx = np.array([j for j in range(n_w) if len(U[j]) == 0], dtype=int)
        active_idx = np.setdiff1d(np.arange(n_w), inactive_idx)
        return active_idx, inactive_idx

    # ---------- add weights (Algorithm 3) ----------
    def compute_sparsity_EP(self, EP_obj, pop_obj):
        # EP_obj: (k,m), pop_obj: (N,m) ; compute SL as product of distances to m nearest neighbors in pop
        if EP_obj.shape[0] == 0:
            return np.array([])
        D = np.linalg.norm(EP_obj[:, None, :] - pop_obj[None, :, :], axis=2)  # (k, N)
        # for each EP, find m nearest in pop
        m = self.m
        sorted_d = np.sort(D, axis=1)[:, :m]
        # prevent 0 distances
        sorted_d[sorted_d <= 1e-12] = 1e-12
        sl = np.prod(sorted_d, axis=1)
        return sl

    def add_weights(self, W, P, F, EP_solutions, EP_obj, nus, z_star):
        # add nus new weights by selecting most sparse EP individuals
        if nus <= 0 or EP_obj.shape[0] == 0:
            return W, P, F
        # compute sparsity relative to current population F (objective space)
        sl = self.compute_sparsity_EP(EP_obj, F)
        # if sl empty skip
        if sl.size == 0:
            return W, P, F
        # add one-by-one the most sparse (update after each addition)
        for _ in range(nus):
            idx_sp = int(np.argmax(sl))
            x_sp = EP_solutions[idx_sp]  # solution in decision space
            f_sp = EP_obj[idx_sp]
            # Eq.(13): generate weight from solution
            denom = (f_sp - z_star).astype(float)
            denom[denom <= 1e-12] = 1e-6
            inv = 1.0 / denom
            w_sp = inv / np.sum(inv)
            # add to W and population
            W = np.vstack([W, w_sp.reshape(1, -1)])
            P = np.vstack([P, x_sp.reshape(1, -1)])
            F = np.vstack([F, f_sp.reshape(1, -1)])
            # remove that EP entry from consideration and recompute sparsities
            sl = np.delete(sl, idx_sp)
            EP_obj = np.delete(EP_obj, idx_sp, axis=0)
            EP_solutions = np.delete(EP_solutions, idx_sp, axis=0)
            if sl.size == 0:
                break
        return W, P, F

    # ---------- update external archive with dominance checks ----------
    def update_EP_with_offspring(self, EP_solutions, EP_obj, offspring_sol, offspring_obj):
        # EP: arrays; if offspring not dominated by any in EP, add and remove dominated
        if EP_solutions is None or len(EP_solutions) == 0:
            EP_solutions = np.atleast_2d(offspring_sol)
            EP_obj = np.atleast_2d(offspring_obj)
            return EP_solutions, EP_obj
        # check if any q in EP dominates offspring
        dominated_by_EP = False
        for q in range(EP_obj.shape[0]):
            if np.all(EP_obj[q] <= offspring_obj) and np.any(EP_obj[q] < offspring_obj):
                dominated_by_EP = True
                break
        if dominated_by_EP:
            return EP_solutions, EP_obj
        # else add offspring and remove dominated ones
        EP_solutions = np.vstack([EP_solutions, offspring_sol.reshape(1, -1)])
        EP_obj = np.vstack([EP_obj, offspring_obj.reshape(1, -1)])
        # remove any dominated by offspring
        keep = []
        for i in range(EP_obj.shape[0]):
            dominated = False
            for j in range(EP_obj.shape[0]):
                if i == j:
                    continue
                if np.all(EP_obj[j] <= EP_obj[i]) and np.any(EP_obj[j] < EP_obj[i]):
                    dominated = True
                    break
            if not dominated:
                keep.append(i)
        EP_solutions = EP_solutions[keep]
        EP_obj = EP_obj[keep]
        # if |EP| > 2*|P| then prune
        if EP_obj.shape[0] > 2 * self.N:
            EP_obj, EP_solutions = self.prune_EP(EP_obj, EP_solutions)
        return EP_solutions, EP_obj

    # ---------- main evolve loop (Algorithm 1) ----------
    def evolve(self):
        # initialize
        self.initialize()
        gen = 0
        # Sold saved
        Sold = np.copy(self.S_old)
        # compute initial S_old as per first evaluation: for each i store gTCH of all current F with weight i
        for i in range(self.W.shape[0]):
            Sold[i, :] = self.g_tchebycheff(self.F, self.W[i], self.z_star)
        # main loop: use generations counted by evaluations / N approx -> iterate until max_evals
        while self.evals < self.max_evals:
            self.evals += 1
            Snew = np.copy(Sold)
            # for each subproblem i
            for i in range(self.N):
                # choose mating pool
                if np.random.rand() < self.delta:
                    E = self.B[i]
                else:
                    E = np.arange(self.N)
                # randomly select two parents from E
                parents = np.random.choice(E, size=2, replace=False)
                p1, p2 = parents[0], parents[1]
                child = self.problem.crossover_mutation(self.P[p1], self.P[p2])
                f_child = self.problem.evaluate(child.reshape(1, -1))[0]
                # update ideal point
                self.z_star = np.minimum(self.z_star, f_child)
                # try to replace up to nr solutions
                c = 0
                E_list = list(E.copy())
                np.random.shuffle(E_list)
                for j in E_list:
                    if c >= self.nr:
                        break
                    g_child = self.g_tchebycheff(f_child.reshape(1, -1), self.W[j], self.z_star)[0]
                    g_current = self.g_tchebycheff(self.F[j].reshape(1, -1), self.W[j], self.z_star)[0]
                    if g_child <= g_current:
                        self.P[j] = child
                        self.F[j] = f_child
                        c += 1
                # after update of subproblem i, update Snew's column i (paper: each column captures function values of all weight vectors after update of subproblem k)
                # i.e., for all weight vectors λ_p, compute gTCH(F, λ_p)
                for p in range(self.N):
                    Snew[p, i] = self.g_tchebycheff(self.F, self.W[p], self.z_star)[p]  # but this returns vector; we need single value per (p,i)
                # Note: the above loop can be simplified: Snew[:, i] = g_tchebycheff(self.F, W_p, z) for each p; do outer loop
                # (we will recompute properly after the subproblem loop to ensure consistent Snew)
                # update evaluation count (one offspring evaluated)

                # maintain EP with offspring per paper (dominance checks)
                self.EP, EP_obj = (self.EP, normalize_objectives(self.F)[np.argwhere(nondominated_sort(self.F)).flatten()]) if False else (self.EP, None)
                # -> We'll instead update EP at end of generation iteratively using offspring
                # For simplicity, we accumulate offspring into EP using function below:
                # But to keep aligned with paper, we update EP per generated child
                if self.EP is None:
                    self.EP = np.atleast_2d(self.P[0])
                    EP_obj_current = np.atleast_2d(self.F[0])
                # update EP with this child
                # To update EP we must store both decision and objective forms
                # Build EP arrays if not yet
                try:
                    EP_dec = np.atleast_2d(self.EP)
                    EP_obj_vals = self.problem.evaluate(EP_dec)
                except Exception:
                    EP_dec = np.zeros((0, self.d))
                    EP_obj_vals = np.zeros((0, self.m))
                # Now call update_EP_with_offspring
                EP_dec, EP_obj_vals = self.update_EP_with_offspring(EP_dec, EP_obj_vals, child, f_child)
                # assign back
                self.EP = EP_dec
                # If EP size > 2*N prune inside update function
                # End for i
            # After finishing all subproblems in this generation, recompute Snew properly
            # Recompute Sold->Snew as matrix: each column k is gTCH(F, λ_p) evaluated after update of subproblem k
            # But since we updated F in place, we'll make Snew such that Snew[p,k] = gTCH(F[k], W[p], z*)? The paper's matrix captures values during evolution; to approximate:
            # For simplicity and stability: compute Snew as following: Snew[p,k] = g_tchebycheff(F[k], W[p], z_star) where F[k] is objective vector of solution of subproblem k
            # Build Snew:
            for p in range(self.N):
                # for each column k
                for k in range(self.N):
                    Snew[p, k] = self.g_tchebycheff(self.F[k].reshape(1, -1), self.W[p], self.z_star)[0]
            # compute similarity with Sold
            sim = self.calc_similarity(Snew, Sold)
            if self.verbose:
                print(f"[gen {self.gen}] evals {self.evals}/{self.max_evals}, similarity={sim:.4f}, EP_size={0 if self.EP is None else len(self.EP)}")
            Sold = Snew.copy()
            # After generation, update EP using nondominated of current population too (per Algorithm 1)
            # combine EP and current P
            try:
                EP_dec = np.vstack([self.EP, self.P]) if (self.EP is not None and len(self.EP) > 0) else self.P.copy()
                EP_obj_vals = self.problem.evaluate(EP_dec)
                # reduce EP by nondominated
                nd_idx = nondominated_sort(EP_obj_vals)
                EP_dec = EP_dec[nd_idx]
                EP_obj_vals = EP_obj_vals[nd_idx]
                # if too big, prune using niche technique
                if EP_obj_vals.shape[0] > 2 * self.N:
                    EP_obj_vals, EP_dec = self.prune_EP(EP_obj_vals, EP_dec)
                self.EP = EP_dec
            except Exception:
                pass
            # check weight update trigger
            progress = float(self.evals) / float(self.max_evals)
            do_period_check = (self.gen % max(1, int(np.ceil(self.period * (self.max_evals / self.N)))) == 0)
            # paper uses gen = Tmax * 5% etc; we check similarity threshold and progress window
            if (self.start <= progress <= self.end) and (sim >= self.sim_threshold) and do_period_check:
                if self.verbose:
                    print(f"[gen {self.gen}] Trigger weight adaptation: similarity {sim:.4f} >= {self.sim_threshold}, progress {progress:.3f}")
                # Delete weights
                # build EP_obj for perpendicular computations
                EP_obj_vals = self.problem.evaluate(self.EP) if (self.EP is not None and len(self.EP) > 0) else np.zeros((0, self.m))
                active_idx, inactive_idx = self.delete_weights(self.W, self.EP, EP_obj_vals, self.z_star)
                nus = len(inactive_idx)
                if nus > 0:
                    # remove inactive weights and corresponding solutions (population rows) per Algorithm 2 line 23
                    # choose to remove same indices in P and F: when weights are removed, their associated subproblem solutions removed
                    # We'll keep only active indices
                    W_active = self.W[active_idx]
                    P_active = self.P[active_idx]
                    F_active = self.F[active_idx]
                    # add new weights using EP
                    EP_obj_vals = self.problem.evaluate(self.EP) if (self.EP is not None and len(self.EP) > 0) else np.zeros((0, self.m))
                    W_new, P_new, F_new = self.add_weights(W_active, P_active, F_active, self.EP, EP_obj_vals, nus, self.z_star)
                    # update state
                    self.W = W_new
                    self.P = P_new
                    self.F = F_new
                    # update neighborhoods
                    distW = np.linalg.norm(self.W[:, None, :] - self.W[None, :, :], axis=2)
                    self.B = np.argsort(distW, axis=1)[:, :self.T]
                    # reset EP per paper: "After adaptation, the EP is reset to empty to minimize computational requirements."
                    self.EP = np.zeros((0, self.d))
                    if self.verbose:
                        print(f"[gen {self.gen}] Weights adapted: removed {nus} weights, new W size={self.W.shape[0]}")
                    # update Sold to new size
                    Sold = np.zeros((self.W.shape[0], self.W.shape[0]))
            # generation increment
            self.gen += 1
            # stop if W changed drastically and population empty etc
            if self.W.shape[0] == 0 or self.P.shape[0] == 0:
                if self.verbose:
                    print("[terminate] no weights or population left")
                break
        # return nondominated set of final population
        nd_idx = nondominated_sort(self.F)
        return self.P[nd_idx], self.F[nd_idx]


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
    ax.set_title('MOEA/D-')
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


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # quick example: small max_evals for testing
    prob = DTLZ2(n_var=7, n_obj=3)
    algo = MOEAD_AWS(prob, n_pop=200, max_evals=200, delta=0.9, nr=2, T_ratio=0.1,
                     pw=0.25, k_subspace=3, start=0.2, end=0.9, period=0.05,
                     sim_threshold=0.99, seed=42, verbose=True)
    pareto_X, pareto_F = algo.evolve()
    print("Result Pareto size:", pareto_X.shape, pareto_F.shape)
    show_result(pareto_F)

'''
超体积： 1605388468735.9292
(98, 3)
size: 98
IGD 1602.2023928940105
'''
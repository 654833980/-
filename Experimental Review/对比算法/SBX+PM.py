# parp_ea_strict.py
import numpy as np
import math

# ======================================================
# === Strict SBX (Simulated Binary Crossover) per Deb ===
# ======================================================
def sbx_crossover_strict(parent1, parent2, pc, eta_c, xl, xu):
    n_var = len(parent1)
    child1 = np.copy(parent1)
    child2 = np.copy(parent2)
    if np.random.rand() <= pc:
        for i in range(n_var):
            if np.random.rand() <= 0.5 and abs(parent1[i] - parent2[i]) > 1e-14:
                x1 = min(parent1[i], parent2[i])
                x2 = max(parent1[i], parent2[i])
                rand = np.random.rand()
                beta = 1.0 + (2.0 * (x1 - xl[i]) / (x2 - x1))
                alpha = 2.0 - beta ** (-(eta_c + 1.0))
                if rand <= (1.0 / alpha):
                    betaq = (rand * alpha) ** (1.0 / (eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1.0))
                c1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

                beta = 1.0 + (2.0 * (xu[i] - x2) / (x2 - x1))
                alpha = 2.0 - beta ** (-(eta_c + 1.0))
                if rand <= (1.0 / alpha):
                    betaq = (rand * alpha) ** (1.0 / (eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1.0))
                c2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

                c1 = np.clip(c1, xl[i], xu[i])
                c2 = np.clip(c2, xl[i], xu[i])

                if np.random.rand() <= 0.5:
                    child1[i] = c2
                    child2[i] = c1
                else:
                    child1[i] = c1
                    child2[i] = c2
            else:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
    return child1, child2

# ======================================================
# === Strict Polynomial Mutation per Deb (2000) ===
# ======================================================
def polynomial_mutation_strict(child, pm, eta_m, xl, xu):
    n_var = len(child)
    for i in range(n_var):
        if np.random.rand() <= pm:
            x = child[i]
            delta1 = (x - xl[i]) / (xu[i] - xl[i])
            delta2 = (xu[i] - x) / (xu[i] - xl[i])
            rand = np.random.rand()
            mut_pow = 1.0 / (eta_m + 1.0)
            if rand <= 0.5:
                xy = 1.0 - delta1
                val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta_m + 1.0))
                deltaq = val ** mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta_m + 1.0))
                deltaq = 1.0 - val ** mut_pow
            x = x + deltaq * (xu[i] - xl[i])
            x = np.clip(x, xl[i], xu[i])
            child[i] = x
    return child

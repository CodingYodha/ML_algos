# 1. Imports
import numpy as np
from cvxopt import matrix, solvers   # QP solver

# 2. Preprocessing
# ------------------------------------------------
# X : (n_samples, n_features)
# y : (n_samples,)  --> must be in {+1, -1}
# Standardize features -> (X - mean) / std
# Ensure dtype=float64

# 3. Kernel function
def kernel(x1, x2, type='rbf', gamma=0.5, degree=3, coef0=1.0):
    if type == 'linear':
        return np.dot(x1, x2.T)
    elif type == 'poly':
        return (np.dot(x1, x2.T) + coef0) ** degree
    elif type == 'rbf':
        # ||x1 - x2||^2 = (x1^2).sum + (x2^2).sum - 2*x1·x2
        x1_sq = np.sum(x1**2, axis=1).reshape(-1, 1)
        x2_sq = np.sum(x2**2, axis=1).reshape(1, -1)
        return np.exp(-gamma * (x1_sq + x2_sq - 2*np.dot(x1, x2.T)))

# 4. Compute Kernel Matrix
K = kernel(X, X, type='rbf', gamma=gamma)

# 5. Formulate QP problem (Dual)
# ------------------------------------------------
# maximize: 1^T α - 1/2 α^T (YKY) α
# subject to: y^T α = 0, 0 ≤ α ≤ C

n = X.shape[0]
Y = np.diag(y)

P = matrix(np.outer(y, y) * K)          # (n,n)
q = matrix(-np.ones(n))
A = matrix(y, (1, n), 'd')
b = matrix(0.0)

G_std = np.diag(-np.ones(n))
h_std = np.zeros(n)
G_slack = np.diag(np.ones(n))
h_slack = np.ones(n) * C
G = matrix(np.vstack((G_std, G_slack)))
h = matrix(np.hstack((h_std, h_slack)))

# 6. Solve QP
solvers.options['show_progress'] = False
solution = solvers.qp(P, q, G, h, A, b)
alphas = np.ravel(solution['x'])

# 7. Identify support vectors
tol = 1e-5
sv = (alphas > tol)
sv_indices = np.where(sv)[0]

# 8. Compute bias term b
b_vals = []
for i in sv_indices:
    if alphas[i] < C - tol:   # margin SVs only
        s = np.sum(alphas[sv] * y[sv] * K[sv_indices, i])
        b_vals.append(y[i] - s)
b = np.mean(b_vals)

# 9. Prediction function
def predict(X_test):
    K_test = kernel(X[sv_indices], X_test, type='rbf', gamma=gamma)
    f = np.sum((alphas[sv] * y[sv])[:, None] * K_test, axis=0) + b
    return np.sign(f)

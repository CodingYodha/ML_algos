import numpy as np
from cvxopt import matrix, solvers
from sklearn.datasets import make_classification
import numpy as np

#generating a synthetic dataset

x_train, y_train = make_classification(
    n_samples=5000,      
    n_features=2,     
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    flip_y=0.01,        
    class_sep=1.0,
    random_state=42
)
y_train = np.where(y_train==0, -1, 1)

x_test, y_test = make_classification(
    n_samples=500,      
    n_features=2,     
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    flip_y=0.01,        
    class_sep=1.0,
    random_state=42
)
y_test = np.where(y_test==0, -1, 1)

# x = np.array([[1,2],[2,3],[2,0],[0,1]], dtype=float)
# y = np.array([1,1,-1,-1], dtype=float)
n = len(x_train)

def normalize(y):
    return (y - np.min(y))/(np.max(y) - np.min(y))

def standardization(x):
    return (x - np.mean(x))/np.std(x)

def rbf_kernel(x1,x2,gamma):

    sq1 = np.sum(x1**2, axis=1).reshape(-1,1)
    sq2 = np.sum(x2**2, axis=1).reshape(1,-1)
    dist_sq=  sq1 + sq2 - 2*np.dot(x1, x2.T)
    return np.exp(  -gamma * dist_sq)


def defining_qp(x1, x2, y,gamma=0.5, c=1):
    K = rbf_kernel(x1, x2, 0.5)
    P = matrix(np.outer(y,y)*K, tc='d')
    q = matrix(-np.ones((n,1)))
    A = matrix(y.reshape(1,-1), tc='d')
    b = matrix(0.0, tc='d')
    G = matrix(np.vstack((-np.eye(n) , np.eye(n))), tc='d')
    h = matrix(np.hstack((np.zeros(n), np.ones(n)*c)), tc='d')

    return K,P, q, G, h, A, b

def solve_qp(P, q, G, h, A, b):
    solvers.options['show_progress'] = True
    solution = solvers.qp(P, q, G, h, A, b)
    alphas = np.ravel(solution['x'])
    return alphas


def extract_supportvec(alphas, tol=1e-5):
    sv_mask = alphas>tol
    ind = np.arange(len(alphas))[sv_mask]
    alphas_sv = alphas[sv_mask]
    sv_x = x[sv_mask]
    sv_y = y[sv_mask]
    b = 0
    for i in range(len(alphas_sv)):
        b += sv_y[i]
        b -= np.sum(alphas_sv * sv_y * K[ind[i], sv_mask])
    b /= len(alphas_sv)

    return sv_x, sv_y, alphas_sv,b 

def project(x_new):
    K_new = rbf_kernel(x_new, sv_x, gamma=0.5)
    return np.dot(K_new,alphas_sv*sv_y )+b

def predict(x_new):
    return np.sign(project(x_new))

x_std = standardization(x_train)

K,P, q, G, h, A, b = defining_qp(x_std,x_std,y_train)
alphas = solve_qp(P, q, G, h, A, b)
sv_x, sv_y, alphas_sv,b = extract_supportvec(alphas)


X_test = np.array([[1.5, 1.5], [0, 0], [2, 2]])
print(predict(X_test))

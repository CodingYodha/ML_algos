import numpy as np
from sklearn.datasets import make_classification
from collections import Counter


X, y = make_classification(
    n_samples=5000,       
    n_features=2,        
    n_informative=2,   
    n_redundant=0,      
    n_clusters_per_class=1,
    random_state=42
)

def euclidean(x1, x2):
    return np.sqrt(
        np.sum((x1[:, np.newaxis, :]-x2[np.newaxis, :, :])**2, axis=2)
        )   

def knn(x,y, k=3):
    distances = euclidean(x,x)
    sorted_d = np.argsort(distances, axis=1)
    sorted_indices = sorted_d[:, 1:k+1]
    preds=[]
    neighbour_labels = y[sorted_indices]

    def majority_vote(labels):
        return np.array([Counter(row).most_common(1)[0][0] for row in labels])

    preds = majority_vote(neighbour_labels)
    accuracy = np.sum(preds==y)/len(y)
    
    return preds, accuracy

arrayy , accuracy= knn(X,y,5)
print(arrayy)
print(len(arrayy))
print(np.sum(arrayy==1))
print("accuracy == ",accuracy)

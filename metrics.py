
import numpy as np

def ndcg_at_k(predictions, targets, k=10):
    ndcg = 0.0
    for pred, true in zip(predictions, targets):
        top_k = np.argsort(pred)[::-1][:k]
        if true in top_k:
            rank = np.where(top_k == true)[0][0] + 1
            ndcg += 1 / np.log2(rank + 1)
    return ndcg / len(targets)

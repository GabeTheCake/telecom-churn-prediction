import numpy as np
from sklearn.metrics import f1_score

def find_best_threshold(y_test, probabilities):
    thresholds = np.linspace(0.1, 0.9, 50)

    best_threshold = 0.5
    best_f1 = 0

    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        score = f1_score(y_test, preds)

        if score > best_f1:
            best_f1 = score
            best_threshold = t

    return best_threshold, best_f1
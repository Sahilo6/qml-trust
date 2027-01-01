"""Classical baselines. All return a 1-D logit for class 1, like the quantum models."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from qmodels import n_params_vqc, NQ


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def matched_hidden(n_features=NQ):
    """Hidden width h so an 8-h-1 MLP has about as many parameters as the VQC: (n+1)h + h + 1."""
    target = n_params_vqc()
    return int(round((target - 1) / (n_features + 2)))


class Classical:
    def __init__(self, kind, seed=0):
        self.kind, self.seed = kind, seed
        if kind == "logreg":
            self.m = LogisticRegression(max_iter=5000)
        elif kind == "mlp_matched":
            self.m = MLPClassifier(hidden_layer_sizes=(matched_hidden(),), max_iter=3000, random_state=seed)
        elif kind == "mlp_default":
            self.m = MLPClassifier(max_iter=3000, random_state=seed)  # sklearn default: 100 hidden units
        elif kind == "svm_rbf":
            self.m = SVC(kernel="rbf", probability=True, random_state=seed)  # Platt scaling
        else:
            raise ValueError(kind)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def logits(self, X, **_):
        if self.kind == "logreg":
            return self.m.decision_function(X)
        return _logit(self.m.predict_proba(X)[:, 1])

    def n_params(self):
        if self.kind == "logreg":
            return self.m.coef_.size + self.m.intercept_.size
        if self.kind.startswith("mlp"):
            return sum(w.size for w in self.m.coefs_) + sum(b.size for b in self.m.intercepts_)
        return int(self.m.n_support_.sum()) + 1  # dual coefficients + bias (nonparametric)

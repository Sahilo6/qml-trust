"""The batched density-matrix simulator must match PennyLane default.mixed (and default.qubit at p=0)."""
import numpy as np
import pennylane as qml
from noisesim import bitstring_probs, NQ
from qmodels import _vqc_ops

rng = np.random.default_rng(1)
theta = rng.uniform(0, 2 * np.pi, (3, NQ, 3))
X = rng.normal(0, 1, (3, NQ))
dev = qml.device("default.mixed", wires=NQ)
worst = 0.0
for entangle in (True, False):
    for p in (0.0, 0.01, 0.05):
        @qml.qnode(dev)
        def ref(x):
            _vqc_ops(x, theta, entangle, p)
            return qml.probs(wires=range(NQ))
        R = np.stack([ref(x) for x in X])
        P = bitstring_probs(X, theta, entangle, p)
        err = np.abs(P - R).max()
        worst = max(worst, err)
        print(f"entangle={entangle} p={p}: max |diff| = {err:.2e}")
assert worst < 1e-10, worst
print("NOISESIM MATCHES default.mixed")

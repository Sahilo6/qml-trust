"""The Qiskit circuit in backends.py must be the same model as the PennyLane VQC in qmodels.py."""
import numpy as np
from qiskit.quantum_info import Statevector

import backends
import qmodels


def _model(entangle, seed):
    m = qmodels.VQC(entangle=entangle, epochs=3, seed=seed)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 8))
    y = (X[:, 0] > 0).astype(float)
    return m.fit(X, y), X


def test_exact_expectations_match():
    for ent in (True, False):
        m, X = _model(ent, 1)
        qc, x = backends.vqc_circuit(m.theta.detach().numpy(), ent, measure=False)
        z_pl = m._z(X[:10]).detach().numpy()
        for k in range(10):
            sv = Statevector(qc.assign_parameters(dict(zip(x, X[k]))))
            p = sv.probabilities()  # Qiskit index: qubit i is bit i (little endian)
            idx = np.arange(256)
            z = np.array([(p * (1 - 2 * ((idx >> i) & 1))).sum() for i in range(8)])
            assert np.abs(z - z_pl[k]).max() < 1e-10, (ent, k, np.abs(z - z_pl[k]).max())


def test_sampler_path_unbiased():
    m, X = _model(True, 2)
    z_pl = m._z(X[:20]).detach().numpy()
    z = backends.vqc_z(m, X[:20], "ideal", shots=200_000, seed=0)
    assert np.abs(z - z_pl).max() < 0.012, np.abs(z - z_pl).max()


if __name__ == "__main__":
    test_exact_expectations_match()
    test_sampler_path_unbiased()
    print("ok")

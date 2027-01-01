"""Quantum models (PennyLane simulators).

VQC: data re-uploading circuit (Perez-Salinas et al. 2020) on 8 qubits, L layers of
  [RY(x_i) on every qubit] -> [Rot(theta) on every qubit] -> [CNOT ring]   (ring omitted when entangle=False)
readout: logit = w . <Z> + b over all 8 qubits (a standard hybrid linear head).

Inference under noise:
  shots: counts ~ Multinomial(shots, Born distribution over all 2^8 bitstrings) per input,
         <Z_i> estimated from those counts. Exact model of finite-shot readout.
  gate noise: density-matrix simulation with a depolarizing channel of strength p after every gate
         (on each wire the gate touches).

Quantum kernel: fidelity kernel k(x,x') = |<phi(x)|phi(x')>|^2 with an IQP-style feature map
  (Havlicek et al. 2019), SVC on the precomputed kernel, Platt scaling for probabilities.
  With shots, each kernel entry is estimated as Binomial(shots, k)/shots (compute-uncompute test).
"""
import numpy as np
import pennylane as qml
import torch

import noisesim
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

NQ = 8
LAYERS = 3


def n_params_vqc(layers=LAYERS):
    return layers * NQ * 3 + NQ + 1


def _vqc_ops(x, theta, entangle, p_noise=0.0):
    """x: (batch, NQ) or (NQ,), theta: (L, NQ, 3)."""
    for l in range(theta.shape[0]):
        for i in range(NQ):
            qml.RY(x[..., i], wires=i)
            if p_noise:
                qml.DepolarizingChannel(p_noise, wires=i)
        for i in range(NQ):
            qml.Rot(theta[l, i, 0], theta[l, i, 1], theta[l, i, 2], wires=i)
            if p_noise:
                qml.DepolarizingChannel(p_noise, wires=i)
        if entangle:
            for i in range(NQ):
                j = (i + 1) % NQ
                qml.CNOT(wires=[i, j])
                if p_noise:
                    qml.DepolarizingChannel(p_noise, wires=i)
                    qml.DepolarizingChannel(p_noise, wires=j)


_dev_pure = qml.device("default.qubit", wires=NQ)


def _make_expval_qnode(entangle):
    @qml.qnode(_dev_pure, interface="torch", diff_method="backprop")
    def circ(x, theta):
        _vqc_ops(x, theta, entangle)
        return [qml.expval(qml.PauliZ(i)) for i in range(NQ)]
    return circ


def _make_probs_qnode(entangle, p_noise):
    dev = qml.device("default.mixed", wires=NQ) if p_noise else _dev_pure

    @qml.qnode(dev, interface="numpy")
    def circ(x, theta):
        _vqc_ops(x, theta, entangle, p_noise)
        return qml.probs(wires=range(NQ))
    return circ


# Z_i eigenvalue of each computational basis state (PennyLane wire 0 = most significant bit)
_BITS = ((np.arange(2 ** NQ)[:, None] >> (NQ - 1 - np.arange(NQ))[None, :]) & 1)
_ZSIGN = 1 - 2 * _BITS  # (256, NQ)


class VQC:
    def __init__(self, entangle=True, layers=LAYERS, epochs=200, lr=0.05, seed=0):
        self.entangle, self.layers, self.epochs, self.lr, self.seed = entangle, layers, epochs, lr, seed
        self.circ = _make_expval_qnode(entangle)

    def _z(self, X):
        out = self.circ(torch.as_tensor(X, dtype=torch.float64), self.theta)
        return torch.stack(out, dim=-1)  # (n, NQ)

    def fit(self, X, y):
        g = torch.Generator().manual_seed(self.seed)
        self.theta = (torch.rand((self.layers, NQ, 3), generator=g, dtype=torch.float64) * 2 * np.pi).requires_grad_()
        self.w = (0.1 * torch.randn(NQ, generator=g, dtype=torch.float64)).requires_grad_()
        self.b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([self.theta, self.w, self.b], lr=self.lr)
        yt = torch.as_tensor(y, dtype=torch.float64)
        lossf = torch.nn.BCEWithLogitsLoss()
        self.loss_curve = []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = lossf(self._z(X) @ self.w + self.b, yt)
            loss.backward()
            opt.step()
            self.loss_curve.append(float(loss.detach()))
        return self

    def _head(self, z):
        return z @ self.w.detach().numpy() + float(self.b.detach())

    def bitstring_probs(self, X, p_noise=0.0):
        if p_noise:  # batched density-matrix simulator, checked against default.mixed in test_noisesim.py
            return noisesim.bitstring_probs(X, self.theta.detach().numpy(), self.entangle, p_noise)
        circ = _make_probs_qnode(self.entangle, 0.0)
        P = np.asarray(circ(np.asarray(X, float), self.theta.detach().numpy()))
        P = np.clip(P, 0, None)
        return P / P.sum(axis=1, keepdims=True)

    def logits(self, X, shots=None, p_noise=0.0, rng=None):
        """Return the 1-D logit for class 1. shots=None means exact expectation values."""
        if shots is None and not p_noise:
            with torch.no_grad():
                return self._head(self._z(X).numpy())
        Pb = self.bitstring_probs(X, p_noise)
        if shots is None:
            z = Pb @ _ZSIGN
        else:
            counts = np.stack([rng.multinomial(shots, p) for p in Pb])
            z = (counts / shots) @ _ZSIGN
        return self._head(z)


# ---------------- quantum kernel ----------------

def _iqp_ops(x, bw, reps=2):
    for _ in range(reps):
        for i in range(NQ):
            qml.Hadamard(wires=i)
            qml.RZ(bw * x[..., i], wires=i)
        for i in range(NQ):
            j = (i + 1) % NQ
            qml.IsingZZ(bw * bw * x[..., i] * x[..., j], wires=[i, j])


@qml.qnode(_dev_pure, interface="numpy")
def _iqp_state(x, bw):
    _iqp_ops(x, bw)
    return qml.state()


def kernel_matrix(A, B, bw):
    SA = np.asarray(_iqp_state(np.asarray(A, float), bw))
    SB = np.asarray(_iqp_state(np.asarray(B, float), bw))
    return np.abs(SA.conj() @ SB.T) ** 2


class QKernelSVM:
    BWS = (0.1, 0.3, 1.0)

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        # bandwidth chosen by 3-fold CV accuracy on the training split only
        skf = StratifiedKFold(3, shuffle=True, random_state=self.seed)
        best = None
        for bw in self.BWS:
            K = kernel_matrix(X, X, bw)
            accs = []
            for a, b in skf.split(X, y):
                m = SVC(kernel="precomputed").fit(K[np.ix_(a, a)], y[a])
                accs.append((m.predict(K[np.ix_(b, a)]) == y[b]).mean())
            if best is None or np.mean(accs) > best[0]:
                best = (np.mean(accs), bw)
        self.bw = best[1]
        self.Xtr = np.asarray(X, float)
        self.svc = SVC(kernel="precomputed", probability=True, random_state=self.seed).fit(
            kernel_matrix(self.Xtr, self.Xtr, self.bw), y)
        return self

    def logits(self, X, shots=None, rng=None):
        K = kernel_matrix(X, self.Xtr, self.bw)
        if shots is not None:
            K = rng.binomial(shots, np.clip(K, 0, 1)) / shots
        p = self.svc.predict_proba(K)[:, 1]
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

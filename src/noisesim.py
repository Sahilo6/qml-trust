"""Batched density-matrix simulator for the VQC circuit with depolarizing noise.

PennyLane's default.mixed runs one input at a time (about 1 s per input at 8 qubits here), which is
too slow for a noise sweep. This module simulates the same circuit for a batch of inputs at once.
Its output is checked against default.mixed in test_noisesim.py.

Two exact simplifications:
 1. The depolarizing channel D_p is unitarily covariant, D(U rho U^dag) = U D(rho) U^dag for any
    single-qubit U on the same wire, and D_p o D_p = D_p' with (1 - 4p'/3) = (1 - 4p/3)^2.
    So "RY(x), D_p, Rot, D_p" on a wire equals "(Rot RY(x)), D_p'" and is applied as one fused step.
 2. Without the CNOT ring the state stays a product state, so each wire is simulated as its own
    2x2 density matrix and the bitstring distribution is the product of the marginals.

rho is stored as an array of shape (B, 2,...,2, 2,...,2): NQ row axes then NQ column axes.
Wire 0 is the first (most significant) axis, matching PennyLane's ordering.
Depolarizing channel (PennyLane convention): rho -> (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)
  which equals (1 - 4p/3) rho + (4p/3) * (I/2 (x) Tr_i rho).
"""
import numpy as np
import torch

NQ = 8
_L = "abcdefghijklmnop"  # row letters 0..7, column letters 8..15
CDT = torch.complex128


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def _rot(phi, theta, omega):
    # PennyLane Rot = RZ(omega) RY(theta) RZ(phi)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s],
                     [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])


def _compose_p(p, k):
    """Depolarizing strength equivalent to k consecutive D_p channels."""
    return 0.75 * (1 - (1 - 4 * p / 3) ** k)


def _apply_1q(rho, U, i):
    """rho <- U rho U^dag on wire i. U is (B,2,2)."""
    rows, cols = _L[:NQ], _L[NQ:2 * NQ]
    r_new = rows[:i] + "x" + rows[i + 1:]
    c_new = cols[:i] + "y" + cols[i + 1:]
    return torch.einsum(f"zx{rows[i]},z{rows}{cols},zy{cols[i]}->z{r_new}{c_new}", U, rho, U.conj())


_CNOT = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=CDT).reshape(2, 2, 2, 2)


def _apply_cnot(rho, i, j):
    # CNOT is a permutation: flip target j where control i == 1, on rows and on columns
    rho = rho.clone()
    ar, ac = 1 + i, 1 + NQ + i
    tr, tc = 1 + j, 1 + NQ + j
    idx = [slice(None)] * rho.ndim
    idx[ar] = 1
    sub = rho[tuple(idx)]
    rho[tuple(idx)] = sub.flip(tr - 1 if tr > ar else tr)
    idx = [slice(None)] * rho.ndim
    idx[ac] = 1
    sub = rho[tuple(idx)]
    rho[tuple(idx)] = sub.flip(tc - 1 if tc > ac else tc)
    return rho


def _depolarize(rho, p, i):
    if not p:
        return rho
    ar, ac = 1 + i, 1 + NQ + i
    red = torch.diagonal(rho, dim1=ar, dim2=ac).sum(-1)  # trace over wire i
    red = red.unsqueeze(ar).unsqueeze(ac)
    shape = [1] * rho.ndim
    shape[ar] = 2
    shape[ac] = 2
    eye = (torch.eye(2, dtype=rho.dtype) / 2).reshape(shape)
    return (1 - 4 * p / 3) * rho + (4 * p / 3) * red * eye


def _layer_unitaries(x, theta):
    """(L, NQ, B, 2, 2): fused Rot(theta[l,q]) @ RY(x[:,q])."""
    L = theta.shape[0]
    out = np.empty((L, NQ, len(x), 2, 2), dtype=complex)
    for l in range(L):
        for q in range(NQ):
            out[l, q] = _rot(*theta[l, q]) @ _ry(x[:, q])
    return out


def _product_probs(x, theta, p):
    """No-entanglement circuit: simulate each wire as a 2x2 density matrix."""
    p2 = _compose_p(p, 2)
    U = _layer_unitaries(x, theta)
    marg = np.empty((len(x), NQ))
    for q in range(NQ):
        rho = np.zeros((len(x), 2, 2), dtype=complex)
        rho[:, 0, 0] = 1
        for l in range(theta.shape[0]):
            rho = U[l, q] @ rho @ U[l, q].conj().transpose(0, 2, 1)
            rho = (1 - 4 * p2 / 3) * rho + (4 * p2 / 3) * np.eye(2)[None] / 2 * np.trace(rho, axis1=1, axis2=2)[:, None, None]
        marg[:, q] = np.real(rho[:, 1, 1])  # P(bit q = 1)
    bits = ((np.arange(2 ** NQ)[:, None] >> (NQ - 1 - np.arange(NQ))[None, :]) & 1)  # (256, NQ)
    P = np.ones((len(x), 2 ** NQ))
    for q in range(NQ):
        P *= np.where(bits[None, :, q] == 1, marg[:, q:q + 1], 1 - marg[:, q:q + 1])
    return P


def bitstring_probs(X, theta, entangle, p, chunk=64):
    """Born distribution over 2^NQ bitstrings for each row of X under depolarizing noise p."""
    X = np.asarray(X, float)
    theta = np.asarray(theta, float)
    if not entangle:
        P = _product_probs(X, theta, p)
    else:
        p2 = _compose_p(p, 2)
        out = []
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            B = len(x)
            U = torch.as_tensor(_layer_unitaries(x, theta), dtype=CDT)
            rho = torch.zeros((B,) + (2,) * (2 * NQ), dtype=CDT)
            rho[(slice(None),) + (0,) * (2 * NQ)] = 1.0
            for l in range(theta.shape[0]):
                for q in range(NQ):
                    rho = _depolarize(_apply_1q(rho, U[l, q], q), p2, q)
                for q in range(NQ):
                    r = (q + 1) % NQ
                    rho = _depolarize(_depolarize(_apply_cnot(rho, q, r), p, q), p, r)
            d = rho.reshape(B, 2 ** NQ, 2 ** NQ)
            out.append(torch.diagonal(d, dim1=1, dim2=2).real.numpy())
        P = np.concatenate(out)
    P = np.clip(P, 0, None)
    return P / P.sum(axis=1, keepdims=True)

"""Checks that the optics really is single-qubit maths, and that characterization recovers the plates."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import unitary_group

from bench_model import NOMINAL_G, SimBench, identify, jones_physical, p0_torch, su2


def same_up_to_phase(A, B):
    return abs(abs(np.trace(A.conj().T @ B)) / 2 - 1) < 1e-12


def test_waveplate_is_su2_rotation():
    rng = np.random.default_rng(0)
    for _ in range(200):
        G, phi = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)
        assert same_up_to_phase(jones_physical(G, phi), su2(G, phi))


def test_qhq_stack_is_universal():
    """Quarter-half-quarter at free angles reaches any single-qubit gate (fidelity > 0.99999)."""
    for s in range(20):
        U = unitary_group.rvs(2, random_state=s)
        def loss(t):
            V = su2(NOMINAL_G[2], t[2]) @ su2(NOMINAL_G[1], t[1]) @ su2(NOMINAL_G[0], t[0])
            return 1 - abs(np.trace(U.conj().T @ V)) / 2
        best = min((minimize(loss, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
                    for x0 in np.random.default_rng(s).uniform(0, np.pi, (8, 3))), key=lambda r: r.fun)
        assert best.fun < 1e-5, (s, best.fun)


def test_characterize_recovers_plates():
    # 550 nm film used at 650 nm (|G| ~ 0.42 pi, 0.85 pi); two plates mounted with the fast axis flipped
    G_true = np.array([0.42, 0.85, -0.42, 0.42, -0.85, -0.42]) * np.pi
    bench = SimBench(6, G_true, servo_sd_deg=0.5, det_rel_sd=0.005, seed=3)
    P = len(G_true)

    G, off, an, rms = identify(bench.measure_p0, P)
    # identifiable only up to a global sign flip (complex conjugation leaves every p0 unchanged)
    sgn = 1 if np.abs(G - G_true).max() < np.abs(G + G_true).max() else -1
    assert np.abs(sgn * G - G_true).max() < 0.1, (G / np.pi, G_true / np.pi)
    assert abs(an - bench.an) < np.deg2rad(2), np.rad2deg([an, bench.an])
    d = np.mod(off - bench.off + np.pi / 4, np.pi / 2) - np.pi / 4
    assert np.abs(d).max() < np.deg2rad(3), np.rad2deg(d)
    # what matters: the identified model predicts the real (noise-free) bench on settings it never saw
    A = np.random.default_rng(99).uniform(0, np.pi, (500, P))
    truth = p0_torch(torch.as_tensor(A + bench.off), G_true, bench.an).numpy()
    pred = p0_torch(torch.as_tensor(A + off), G, an).numpy()
    print(f"identify: rms fit residual {rms:.4f}, held-out p0 error rms {np.sqrt(np.mean((pred - truth) ** 2)):.4f}")
    assert np.sqrt(np.mean((pred - truth) ** 2)) < 0.01


if __name__ == "__main__":
    test_waveplate_is_su2_rotation(); test_qhq_stack_is_universal(); test_characterize_recovers_plates()
    print("ok")

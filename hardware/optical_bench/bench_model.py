"""Polarization-optics testbed for a single-qubit data re-uploading classifier.

WHAT THIS IS (and is not). The polarization of a light beam is described by a Jones vector, which obeys
exactly the same mathematics as a single qubit: |0> = horizontal (H), |1> = vertical (V). A waveplate with
retardance G whose fast axis sits at angle phi applies the SU(2) rotation

    W(G, phi) = cos(G/2) I - i sin(G/2) (cos 2phi Z + sin 2phi X)          (up to a global phase)

and an analyzer + light sensor measures p0 = |<H|psi>|^2 as an intensity ratio (Malus's law = Born rule).
So a stack of servo-rotated waveplates is a physical implementation of single-qubit circuits, and the
data re-uploading classifier of Perez-Salinas et al. (2020) runs on it with servo angles that depend on x.

It is CLASSICAL light: there is no entanglement, and no quantum shot noise (the noise is detector noise,
servo error, retardance error and thermal drift). It is a cheap physical testbed for the paper's
calibrate-then-drift question, not a quantum computer, and must be described that way in any write-up.

Model (L layers, d input features):
    psi = W_{L,3} W_{L,2} W_{L,1} ... W_{1,3} W_{1,2} W_{1,1} |H>,   W_{l,k} = W(G_k, phi_{l,k}(x))
    phi_{l,k}(x) = a_{l,k} . x + b_{l,k}          (one servo per plate, 3 plates per layer: Q, H, Q)
    logit = w (2 p0 - 1) + c                       (same <Z> readout as the paper's VQC head)
"""
import numpy as np
import torch

PLATES_PER_LAYER = 3
NOMINAL_G = (np.pi / 2, np.pi, np.pi / 2)  # quarter, half, quarter wave


def jones_physical(G, phi):
    """Textbook waveplate Jones matrix R(-phi) diag(1, e^{iG}) R(phi) in the H/V basis."""
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, s], [-s, c]])
    return R.T @ np.diag([1, np.exp(1j * G)]) @ R


def su2(G, phi):
    Z = np.array([[1, 0], [0, -1]]); X = np.array([[0, 1], [1, 0]])
    return np.cos(G / 2) * np.eye(2) - 1j * np.sin(G / 2) * (np.cos(2 * phi) * Z + np.sin(2 * phi) * X)


# ---------------- differentiable simulator (torch) ----------------

def _w_torch(G, phi):
    """Batched W(G, phi) for phi of shape (n,), returns (n, 2, 2) complex."""
    G = torch.as_tensor(G, dtype=torch.float64)
    c, s = torch.cos(G / 2) * torch.ones_like(phi), torch.sin(G / 2) * torch.ones_like(phi)
    c2, s2 = torch.cos(2 * phi), torch.sin(2 * phi)
    a = torch.complex(c, -s * c2)                          # <0|W|0>
    b = torch.complex(torch.zeros_like(phi), -s * s2)      # <0|W|1> = <1|W|0>
    d = torch.complex(c, s * c2)                           # <1|W|1>
    return torch.stack([torch.stack([a, b], -1), torch.stack([b, d], -1)], -2)


def p0_torch(angles, G, analyzer=0.0):
    """angles: (n, L*3) plate angles in radians, G: retardances (L*3,), analyzer: angle of the analyzer's
    pass axis relative to the input polarizer (0 = H). Returns p0 (n,), the fraction of light the analyzer
    passes. Differentiable in angles, G and analyzer."""
    angles = torch.as_tensor(angles, dtype=torch.float64)
    G = torch.as_tensor(G, dtype=torch.float64)
    n = angles.shape[0]
    psi = torch.zeros(n, 2, dtype=torch.complex128); psi[:, 0] = 1
    for k in range(angles.shape[1]):
        psi = torch.einsum("nij,nj->ni", _w_torch(G[k], angles[:, k]), psi)
    an = torch.as_tensor(analyzer, dtype=torch.float64)
    return (torch.cos(an) * psi[:, 0] + torch.sin(an) * psi[:, 1]).abs() ** 2


class BenchClassifier:
    """Single-qubit re-uploading classifier whose parameters are servo-angle maps."""

    def __init__(self, d, layers=2, G=None, analyzer=0.0, seed=0):
        self.d, self.L, self.analyzer = d, layers, float(analyzer)
        self.G = np.array(G if G is not None else NOMINAL_G * layers, float)
        g = torch.Generator().manual_seed(seed)
        P = layers * PLATES_PER_LAYER
        self.A = (0.5 * torch.randn(P, d, generator=g, dtype=torch.float64)).requires_grad_()
        self.B = (torch.rand(P, generator=g, dtype=torch.float64) * np.pi).requires_grad_()
        self.w = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
        self.c = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    def angles(self, X):
        """Plate angles in radians for each input, wrapped to [0, pi) (a waveplate is pi-periodic)."""
        with torch.no_grad():
            a = torch.as_tensor(X, dtype=torch.float64) @ self.A.T + self.B
        return np.mod(a.numpy(), np.pi)

    def _logit_t(self, X):
        a = torch.as_tensor(X, dtype=torch.float64) @ self.A.T + self.B
        return self.w * (2 * p0_torch(a, self.G, self.analyzer) - 1) + self.c

    def fit(self, X, y, epochs=300, lr=0.05):
        opt = torch.optim.Adam([self.A, self.B, self.w, self.c], lr=lr)
        yt = torch.as_tensor(y, dtype=torch.float64)
        f = torch.nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            opt.zero_grad(); loss = f(self._logit_t(X), yt); loss.backward(); opt.step()
        return self

    def logit_from_p0(self, p0):
        return float(self.w.detach()) * (2 * np.asarray(p0) - 1) + float(self.c.detach())


# ---------------- simulated bench (for the dry run before any parts arrive) ----------------

class SimBench:
    """What the physical bench would return, with its main error sources.

    servo_sd_deg   random servo positioning error per move (SG90-class servos: ~1 deg)
    offset_deg     fixed per-servo zero offset (estimated by identify())
    analyzer_deg   zero offset of the analyzer servo (estimated by identify())
    G_true         actual retardances (film plates are made for one wavelength; at 650 nm a 550 nm
                   quarter-wave film is ~0.42 pi, not 0.5 pi)
    det_rel_sd     relative detector noise per intensity reading
    """

    def __init__(self, n_plates, G_true, offset_deg=None, analyzer_deg=None, servo_sd_deg=1.0, det_rel_sd=0.01,
                 seed=0):
        self.rng = np.random.default_rng(seed)
        self.G = np.array(G_true, float)
        self.off = np.deg2rad(offset_deg if offset_deg is not None else self.rng.uniform(-6, 6, n_plates))
        self.an = np.deg2rad(analyzer_deg if analyzer_deg is not None else self.rng.uniform(-4, 4))
        self.servo_sd = np.deg2rad(servo_sd_deg)
        self.det = det_rel_sd

    def drift(self, dG_frac=0.0, doff_deg=0.0):
        """Slow change between calibration and deployment (temperature, mount creep)."""
        self.G = self.G * (1 + dG_frac)
        self.off = self.off + np.deg2rad(doff_deg) * self.rng.standard_normal(len(self.off))

    def measure_p0(self, angles):
        """angles: (n, P) commanded plate angles (radians). Returns measured I_H / (I_H + I_V), where the
        analyzer is commanded to 0 and then to 90 deg (two readings, each with its own servo error)."""
        a = angles + self.off + self.servo_sd * self.rng.standard_normal(angles.shape)
        aH = self.an + self.servo_sd * self.rng.standard_normal()
        p = p0_torch(torch.as_tensor(a), self.G, aH).numpy()
        iH = p * (1 + self.det * self.rng.standard_normal(len(p)))
        iV = (1 - p) * (1 + self.det * self.rng.standard_normal(len(p))) + 1e-9
        return np.clip(iH / (iH + iV), 0, 1)


def identify(measure_many, n_plates, n_angles=37, n_random=60, seed=0):
    """In-situ system identification of the bench: signed retardance G_k and servo zero offset off_k of every
    plate, from measurements only. measure_many(commanded angles (n, P)) -> measured p0 (n,).

    1. Sweep each plate with the others commanded to 0 and fit the single-plate law
       p0 = 1 - sin^2(G/2) sin^2(2(phi + off))  -> starting values for |G| and off.
    2. Measure n_random random settings, then fit ALL plates jointly with the full forward model, once per
       sign pattern. Signs matter because a plate at phi + 90 deg is the inverse rotation,
       W(G, phi + pi/2) = W(-G, phi), which a single-plate sweep cannot see. Flipping every sign at once is
       complex conjugation and leaves every p0 unchanged, so plate 0 is the positive reference.
    The analyzer's own zero offset is fitted jointly as one more parameter.
    Returns (G signed, off in [-pi/4, pi/4], analyzer offset) and the RMS residual of the joint fit."""
    import itertools
    from scipy.optimize import least_squares
    P, grid = n_plates, np.linspace(0, np.pi, n_angles)
    A_all, p_all, G0, off0 = [], [], np.zeros(P), np.zeros(P)
    for k in range(P):
        A = np.zeros((n_angles, P)); A[:, k] = grid
        p = measure_many(A)
        A_all.append(A); p_all.append(p)
        f = lambda t: 1 - np.sin(t[0] / 2) ** 2 * np.sin(2 * (grid + t[1])) ** 2 - p
        r = min((least_squares(f, [g, o], bounds=([0, -np.pi / 4], [np.pi, np.pi / 4]))
                 for g in (0.5, 1.5, 2.8) for o in (-0.5, -0.2, 0.0, 0.2, 0.5)), key=lambda r: r.cost)
        G0[k], off0[k] = r.x
    A = np.random.default_rng(seed).uniform(0, np.pi, (n_random, P))
    A_all.append(A); p_all.append(measure_many(A))
    A_all, p_all = np.vstack(A_all), np.concatenate(p_all)

    At, pt = torch.as_tensor(A_all), torch.as_tensor(p_all)
    model = lambda t: p0_torch(At + t[P:2 * P], t[:P], t[2 * P]) - pt
    resid = lambda t: model(torch.as_tensor(t)).numpy()
    jac = lambda t: torch.func.jacfwd(model)(torch.as_tensor(t)).numpy()

    best = None
    for s in itertools.product((1, -1), repeat=P - 1):
        sg = np.array((1,) + s)
        lo = np.concatenate([np.where(sg > 0, 0, -np.pi), np.full(P, -np.pi / 4), [-np.pi / 8]])
        hi = np.concatenate([np.where(sg > 0, np.pi, 0), np.full(P, np.pi / 4), [np.pi / 8]])
        x0 = np.clip(np.concatenate([sg * G0, off0, [0.0]]), lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, x0, jac=jac, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return best.x[:P], best.x[P:2 * P], float(best.x[2 * P]), float(np.sqrt(np.mean(best.fun ** 2)))

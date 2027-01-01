"""Hardware-ready execution of a trained VQC: the same circuit as qmodels.VQC, built in Qiskit.

One function, `vqc_z(model, X, backend, shots, seed)`, returns the estimated <Z_i> (n, 8) for a
trained qmodels.VQC on any backend:

  backend="ideal"                exact statevector (checked against PennyLane in test_backends.py)
  backend="fake:<Device>"        Aer with the noise model and coupling map of an IBM device snapshot
                                 (e.g. fake:FakeFez): readout error, T1/T2, gate errors, routing
  backend=<a Qiskit BackendV2>   anything with a Sampler, e.g. a real IBM device:
                                     from qiskit_ibm_runtime import QiskitRuntimeService
                                     be = QiskitRuntimeService().backend("ibm_fez")
                                 or an Amazon Braket device through qiskit-braket-provider.

The circuit is transpiled ONCE with the inputs x as free parameters (theta is bound first), so the
physical layout and SWAP routing are identical for every input, as they would be on hardware.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector

NQ = 8


def vqc_circuit(theta, entangle, measure=True):
    """theta: (L, 8, 3) numpy. Matches qmodels._vqc_ops gate for gate.
    PennyLane Rot(a, b, c) = RZ(c) RY(b) RZ(a), i.e. RZ(a) is applied first."""
    x = ParameterVector("x", NQ)
    qc = QuantumCircuit(NQ, NQ if measure else 0)
    for l in range(theta.shape[0]):
        for i in range(NQ):
            qc.ry(x[i], i)
        for i in range(NQ):
            a, b, c = (float(v) for v in theta[l, i])
            qc.rz(a, i)
            qc.ry(b, i)
            qc.rz(c, i)
        if entangle:
            for i in range(NQ):
                qc.cx(i, (i + 1) % NQ)
    if measure:
        qc.measure(range(NQ), range(NQ))
    return qc, x


def _z_from_counts(counts, shots):
    """counts: dict bitstring -> n (Qiskit order, clbit 0 rightmost). Returns <Z_i> for i = 0..7."""
    z = np.zeros(NQ)
    for bits, n in counts.items():
        b = bits.replace(" ", "")[::-1]
        z += n * (1 - 2 * np.array([int(c) for c in b[:NQ]]))
    return z / shots


def resolve(backend):
    if not isinstance(backend, str):
        return backend
    from qiskit_aer import AerSimulator
    if backend == "ideal":
        return AerSimulator(method="statevector")
    if backend.startswith("fake:"):
        from qiskit_ibm_runtime import fake_provider
        dev = getattr(fake_provider, backend[5:])()
        return AerSimulator.from_backend(dev)
    raise ValueError(backend)


def compile_vqc(model, backend, opt_level=3, seed=0):
    theta = model.theta.detach().numpy()
    qc, x = vqc_circuit(theta, model.entangle)
    be = resolve(backend)
    tqc = transpile(qc, be, optimization_level=opt_level, seed_transpiler=seed)
    return be, tqc, x


def run_z(be, tqc, x, X, shots, seed=0, batch=300):
    """Execute the compiled circuit for every row of X and return estimated <Z> (n, 8)."""
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=be)
    if hasattr(sampler.options, "simulator"):
        sampler.options.simulator.seed_simulator = seed
    out = []
    for s in range(0, len(X), batch):
        Xb = np.asarray(X[s:s + batch], float)
        pub = (tqc, Xb, shots)  # parameter values broadcast over the batch
        res = sampler.run([pub]).result()[0]
        creg = next(iter(res.data.values()))
        out += [_z_from_counts(c, shots) for c in creg.get_counts_list()] if hasattr(creg, "get_counts_list") \
            else [_z_from_counts(creg.get_counts(i), shots) for i in range(len(Xb))]
    return np.array(out)


def vqc_z(model, X, backend="ideal", shots=1024, seed=0):
    be, tqc, x = compile_vqc(model, backend, seed=seed)
    return run_z(be, tqc, x, X, shots, seed)


def circuit_stats(tqc):
    ops = tqc.count_ops()
    two_q = sum(n for g, n in ops.items() if g in ("cx", "cz", "ecr", "swap"))
    return {"depth": tqc.depth(), "two_qubit_gates": int(two_q),
            "physical_qubits": sorted({tqc.find_bit(q).index for inst in tqc.data for q in inst.qubits})}

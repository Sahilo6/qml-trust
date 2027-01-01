# qml-trust

How trustworthy are quantum classifiers? Calibration and conformal prediction for variational and kernel quantum models against matched classical baselines, under shot and gate noise.

## Reproduce

```bash
pip install pennylane torch scikit-learn joblib matplotlib medmnist qiskit qiskit-aer qiskit-ibm-runtime
python -c "import medmnist; [getattr(medmnist, c)(split='train', download=True, root='data') for c in ('PneumoniaMNIST','BreastMNIST')]"
cd src
python test_conformal.py     # conformal coverage sanity check
python test_noisesim.py      # batched density-matrix simulator == PennyLane default.mixed
python run_all.py            # full sweep -> results/results.json (about 1 h on 8 cores)
python diagnose.py           # mechanism diagnostics -> results/diagnostics.json (~15 min)
python test_backends.py      # Qiskit circuit == PennyLane VQC
python run_device.py         # IBM device noise models -> results/device/*.json (~2-3 h, mostly the entangled VQC)
python tables.py             # paper/tab_*.tex and paper/numbers.tex
python figures.py            # paper/figs/*.pdf
cd ../paper && tectonic main.tex
```

Every number in the paper is a macro in `paper/numbers.tex`, generated from `results/results.json` and `results/device/`.

## Layout
- `src/data.py`: datasets (3 generators vendored from XanaduAI/qml-benchmarks, Apache-2.0, see `src/qmlb_data/LICENSE`; PneumoniaMNIST and BreastMNIST via PCA to 8 features)
- `src/qmodels.py`: VQC (with and without entanglement), quantum fidelity kernel, shot-noise readout
- `src/noisesim.py`: batched density-matrix simulator with depolarizing noise
- `src/cmodels.py`: classical baselines (logistic regression, parameter-matched MLP, default MLP, RBF-SVM)
- `src/conformal.py`: temperature scaling, ECE, LAC and APS split conformal prediction
- `src/backends.py`: the VQC as a Qiskit circuit; runs on an ideal simulator, an IBM device noise model, or a real IBM chip
- `src/run_device.py`: device-noise experiment (Heron-class FakeFez / FakeMarrakesh)
- `hardware/`: taking it onto hardware. `ibm/run_ibm.py` (real IBM chip, free Open Plan, calibrate month 1 / deploy month 2) and `optical_bench/` (Amazon-parts polarization bench: model, calibration, Arduino firmware, dry run). Start with `hardware/README.md`.

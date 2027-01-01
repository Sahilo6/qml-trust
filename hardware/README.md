# Taking the paper onto hardware

The paper's question is whether a quantum classifier's uncertainty survives the move from the simulator it
was calibrated on to the noisy device it is used on. Everything in this folder is about answering that on
real devices, in three tiers that cost nothing, nothing, and a few thousand rupees.

| Tier | What runs | Cost | Status |
|---|---|---|---|
| 0. IBM device noise models | the paper's VQCs, routed onto real IBM chip layouts, with each chip's calibrated readout, gate and T1/T2 errors | free, local | **done**: `src/run_device.py`, Section "Device noise" of the paper |
| 1. Real IBM quantum computer | the same circuits on `ibm_fez`-class hardware; calibrate in month 1, deploy in month 2 | free (Open Plan, 10 min/month) | **ready to run**: `ibm/run_ibm.py`, rehearsed with `--dry-run` |
| 2. Polarization-optics bench | a single-qubit re-uploading classifier on servo-rotated waveplates | about ₹3,000-6,000 of parts | **designed and simulated**: `optical_bench/`, firmware untested until parts arrive |

Amazon's own quantum service (Amazon Braket) was considered and rejected for now: it bills $0.30 per task
plus a per-shot fee (checked 1 Dec 2026, aws.amazon.com/braket/pricing), and every test input is a
separate circuit, so one test set would cost hundreds of dollars. IBM's free plan runs a whole parameter
sweep as one job.

## Tier 1: real IBM hardware (free)

1. Make a free account at quantum.cloud.ibm.com (Open Plan) and copy your API key.
2. Save it locally once (it stays in `~/.qiskit`, never in this repo):
   ```
   python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='PASTE', set_as_default=True)"
   ```
3. Rehearse locally (no account used): `python ibm/run_ibm.py --phase calibrate --dry-run --limit 30`
4. Month 1: `python ibm/run_ibm.py --phase calibrate --backend ibm_fez` prints a usage estimate and stops;
   add `--yes` to submit. Default is BreastMNIST, seed 0, the VQC without entanglement (8 qubits, no
   two-qubit gates, about 470 circuits): estimated at roughly 3-4 minutes. Check the real usage on the
   dashboard after the job, the estimate is rough.
5. Month 2 (new allowance): `python ibm/run_ibm.py --phase deploy --backend ibm_fez --yes` runs the test set
   again and writes the drift table: calibrated in month 1, deployed in month 2.

That month-1 vs month-2 comparison is the result no simulator can produce: real calibration drift of a
real chip, measured as loss of conformal coverage. If the run works, it is a short follow-up paper or a
new section, and IBM's Quantum Credits program (for researchers) can give more time.

The entangled VQC needs about 60 two-qubit gates after routing on the heavy-hex layout; run it only after
the 8-qubit one works, with `--model vqc`.

## Tier 2: the optical bench (Amazon parts)

Honest framing first. Polarized light obeys exactly single-qubit mathematics: a waveplate is an SU(2)
rotation (`test_bench.py` checks this to 1e-12) and an analyzer measures the Born probability as an
intensity ratio. With ordinary laser light it is a **classical emulation of one qubit**: no entanglement
and no quantum shot noise. It is a physical testbed for calibrate-then-drift (servo error, retardance
error, temperature drift are real), not a quantum computer. Describe it that way everywhere.

### Parts

Prices are rough ranges from typical listings, check before buying.

| Part | Search for | Qty | Approx. |
|---|---|---|---|
| Arduino Uno R3 (or Nano) + USB cable | "Arduino Uno R3" | 1 | ₹450-900 |
| Micro servo, metal gear | "MG90S servo" (SG90 works, worse repeatability) | 7 | ₹150-250 each |
| Red laser module, 650 nm, 5 V | "KY-008 laser module" or "650nm 5mW laser diode module" | 1 | ₹100-200 |
| Light sensor, I2C, 16-bit | "BH1750 module" (upgrade: "TSL2591") | 1 | ₹150-300 |
| Linear polarizer film sheet | "linear polarizer film sheet" | 1 | ₹300-700 |
| 5 V 2 A+ supply for the servos | "5V 3A adapter" + "DC barrel jack breadboard" | 1 | ₹250-400 |
| Breadboard, jumper wires | "breadboard jumper wire kit" | 1 | ₹200-300 |
| Waveplates | not reliably on Amazon: **Edmund Optics India** retarder film λ/4 (WP140HE) ×4 and λ/2 (WP280) ×2, 25 mm; **free fallback**: clear cellophane or packing tape, 1-4 layers per plate | 6 | varies |
| Mounts | 3D-printed servo horns with a 15 mm hole, or cardboard and hot glue on a wooden plank | | ₹0-300 |

The waveplates do not need to be exact. `bench_model.identify()` measures every plate's actual
retardance, which way its fast axis points, each servo's zero offset and the analyzer's offset from the
bench itself (in the test, 6 plates with unknown retardances and two plates mounted flipped are recovered,
and the fitted model predicts held-out settings to 0.005 in probability). So cellophane works. Real
retarder film just gives cleaner rotations.

### Layout

```
laser -> fixed polarizer (H) -> [Q H Q] layer 1 -> [Q H Q] layer 2 -> analyzer (servo) -> BH1750
          film taped in place     3 servos           3 servos          0 deg / 90 deg
```
Every waveplate sits on a servo horn so it can rotate around the beam. Shield the sensor from room light
(a cardboard tube). Wiring is in the header of `optical_bench/firmware/bench/bench.ino`.

### Running it

```
cd optical_bench
python test_bench.py                                   # maths + calibration checks (no hardware)
python bench_experiment.py --sim                       # full dry run on the simulated bench
python bench_experiment.py --port /dev/tty.usbmodemXXXX --phase day0
python bench_experiment.py --port /dev/tty.usbmodemXXXX --phase day1   # hours/days later, don't touch it
```
About 1.5 s per input (servo settling plus two light readings); calibration plus one session is about
15 minutes. Training happens in software on the identified model, so the bench is only used for the
measurements the paper is about.

### Bring-up order (do not skip)

1. Firmware only, no servos: `P` must answer `BENCH 1 7`; `M 3` must return numbers that change when you
   cover the sensor.
2. One servo on the external supply: check that `S 0 ...` and `S 180 ...` really are 180 deg apart; adjust
   `US_MIN`/`US_MAX` in the sketch if not.
3. Laser + polarizer + analyzer only: rotating the analyzer must trace Malus's law (bright, dark 90 deg
   later). If the dark reading is not near the dark level, the sensor is saturated or seeing room light.
4. Add plates one at a time, run `test_bench.py`-style sweeps, then the full `identify`.

## What goes into the paper

- Tier 0 results are in the paper now (Section "Device noise").
- Tier 1 results, if you run them, are the strongest addition; they belong in a v2 on arXiv (free; v1 stays
  citable).
- Tier 2 is a good demo for MEXT/MS interviews and a possible short workshop paper. Keep it out of the main
  paper unless it is run and described as a classical emulation.

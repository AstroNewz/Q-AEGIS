# Q-AEGIS

Ishan Narayan Shukla, Department of Computer Science & Engineering, IIIT Manipur

<!-- BEGIN REFERENCE ABSTRACT -->

Q-AEGIS fits local SU(2) frames for calibrated idle noise, trains exchange circuits in a fixed magnetization sector, and verifies selected-CI benchmarks from hashed shot records. In the seeded 8-qubit simulation, both arms retained 38 distinct determinants.

<!-- END REFERENCE ABSTRACT -->

## Workflow

```mermaid
---
config:
  flowchart:
    nodeSpacing: 28
    rankSpacing: 24
    padding: 8
---
flowchart TD
    model["hamiltonians.py<br/>H, S², spin sector"] --> ledger["Preflight ledger"]
    calibration["Calibration, seeds, budgets"] --> ledger
    ledger --> frame["subspace_finder.py<br/>Fit SU(2) frames"]
    ledger --> sampler["entropy_sampler.py<br/>Fit paired exchange circuits"]
    frame --> workload["Workload<br/>Frames and circuits"]
    sampler --> workload
    workload --> simulator["noise_models.py<br/>Idle and readout"]
    workload --> device["OpenQASM<br/>Device execution"]
    simulator --> shots["Ordered shot record"]
    device --> shots
    shots --> verifier["verifier.py<br/>Hashes, ED and sampled CI"]
    ledger -.-> verifier
    workload -.-> verifier
    verifier --> classical["classical_pt2.py<br/>PT2 and uniform CI"]
    verifier --> receipt["Postflight receipt"]
    classical --> receipt
    receipt --> figures["plotting.py<br/>Diagnostics"]
```

## Verified reference

<!-- BEGIN REFERENCE RESULTS -->

The frustrated reference uses seed 42, `synthetic-v1` calibration, and a 70-determinant spin sector. CI gaps are relative to the exact sector ground energy of -3.025776846730 exchange units. [Sealed receipt](artifacts/postflight_receipt.json)

| Metric | Entropy ($\beta=0.65$) | Control ($\beta=0$) |
| --- | ---: | ---: |
| In-sector shots | 97 / 256 | 112 / 256 |
| Distinct determinants | 38 | 38 |
| Shannon entropy (nats) | 3.371974140169 | 3.330645335335 |
| Sampled CI gap | 0.011138867532 | 0.010910781026 |
| PT2-ranked CI gap | **0.001886197560** | **0.001886197560** |
| Uniform CI mean gap | 0.850401295814 | 0.850401295814 |

![Per-qubit Pauli overlap for identity and optimized frames](assets/frame_survival.png)

*Mean modeled Pauli overlap is 0.818204674120 after the fit and 0.745203602249 in the identity frame.*

![Determinant support, entropy, and dimension-matched CI gaps](assets/sampling_benchmark.png)

*PT2 is closest to exact at both matched dimensions. Uniform whiskers span the 5th to 95th percentiles across 64 draws per dimension.*

<!-- END REFERENCE RESULTS -->

## Quickstart

Use an active Python 3.12 virtual environment. Run `pip install -e .` to install the package. The reference workflow uses the pinned versions in `requirements.txt`.

```sh
pip install -r requirements.txt
pytest
python scripts/run_benchmark.py run --model frustrated --qubits 8 --shots 256 --seed 42 --output runs/reference-42
python scripts/run_benchmark.py verify --output runs/reference-42
python scripts/generate_figures.py --receipt runs/reference-42/postflight_receipt.json --output-dir runs/reference-42/figures
```

Verification prints the receipt digest.

<!-- BEGIN REFERENCE VERIFICATION -->

```text
receipt SHA-256 4cdd4e7408eb8b6c922f8aa01fc022937f9ab314602a2ba5c88d359903306dfa
```

<!-- END REFERENCE VERIFICATION -->

Regenerate the published plots and README values with `python scripts/generate_figures.py --readme README.md`.

## Cross-Backend Hardware Calibration & Drift Stress-Test

The stress test simulates IBM's archived Eagle and Heron calibration profiles. Each logical CX uses the median native two-qubit gate duration and infidelity, modeled by relaxation on the active pair and residual depolarization. A calibrated idle and directional readout follow the circuit. Q-AEGIS encodes in a frame fitted to the nominal calibration and decodes with its inverse after the idle. [IBM fake provider](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider)

At scale $c=3$, each CX is replaced by $\mathrm{CX}\,\mathrm{CX}^{\dagger}\,\mathrm{CX}$. Linear ZNE reuses the unrotated histogram at $c=1$, extrapolates to zero scale, and clips negative weights before normalization. Paired nominal and drifted runs share the first shot batch and the random draws for the second batch. The synthetic Hamiltonian defines its exchange unit in hartree for reporting errors in mHa.

<!-- BEGIN REFERENCE CROSS BACKEND -->

The 6-qubit run uses seed 42, 20,000 shots per circuit and condition, and dimension $d=10$. After shot 10,000, the drift condition reduces $T_1$ and $T_2$ by 25% and adds 1.5 percentage points to $P(0|1)$. [Sealed receipt](artifacts/cross_backend_receipt.json)

Cells give absolute projected energy error in mHa / determinant count. The sampler columns count positive in-sector support before dimension matching. PT2 reports its selected basis size.

| IBM profile | Noise | Unrotated VQC | Linear ZNE | Q-AEGIS | Classical PT2 |
| --- | --- | ---: | ---: | ---: | ---: |
| FakeSherbrooke (Eagle r3) | Nominal | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 10 |
| FakeSherbrooke (Eagle r3) | Drifted | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 10 |
| FakeTorino (Heron r1) | Nominal | 9.224092728 / 20 | 9.224092728 / 19 | 9.224092728 / 20 | 9.224092728 / 10 |
| FakeTorino (Heron r1) | Drifted | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 20 | 9.224092728 / 10 |
| FakeMarrakesh (Heron r2) | Nominal | 9.224092728 / 20 | 9.224092728 / 19 | 9.224092728 / 20 | 9.224092728 / 10 |
| FakeMarrakesh (Heron r2) | Drifted | 9.224092728 / 20 | 9.224092728 / 15 | 9.224092728 / 20 | 9.224092728 / 10 |

![Projected energy error and determinant support by IBM profile](assets/cross_backend_drift_benchmark.png)

*All methods reach the same projected energy at the registered dimension. Q-AEGIS histogram total variation under drift ranges from 0.02575 to 0.0313 across the profiles.*

<!-- END REFERENCE CROSS BACKEND -->

The isolated verifier checks batch budgets and ledger digests before recomputing the projected energies and support from the count histograms. [Preflight ledger](artifacts/cross_backend_preflight_ledger.json) · [Shot histograms](artifacts/cross_backend_counts.json)

```sh
pip install -e ".[ibm]"
python scripts/run_cross_backend_stress.py --qubits 6 --shots 20000 --seed 42
python scripts/run_cross_backend_stress.py --verify
python scripts/generate_figures.py --readme README.md
```

The runner uses pinned analytical medians when the IBM package is absent. To reproduce that mode in a separate run directory, pass `--profiles analytical --output runs/cross-backend-analytical`.

## Benchmark design

- **Spin models.** Both models use spin-$1/2$ exchange, $H=\sum_{ij}J_{ij}\,\boldsymbol{\sigma}_i\cdot\boldsymbol{\sigma}_j/4$. The frustrated Heisenberg chain alternates nearest-neighbor exchange and adds antiferromagnetic next-nearest-neighbor exchange. The synthetic [2Fe-2S] model couples a four-site exchange core to an optional spin tail. The benchmark uses $S_z=0$ for even lengths and $S_z=1/2$ for odd lengths.
- **Frame fit.** Local SU(2) rotations maximize Pauli overlap on the encoded logical $XY$ plane. The model uses maximally mixed spectators and contracts the transverse components by $e^{-t/T_2}\prod_j\cos(t\omega_{ij})$ and the longitudinal component by $e^{-t/T_1}$. These are modeled local retention scores under finite relaxation.
- **Sampling.** The two arms share an exchange ansatz, initial parameters, and shot seed. The ideal-state loss is $\langle H\rangle+\lambda_S\langle S^2\rangle-\beta H_{\mathrm{Shannon}}(p)$ with the control at $\beta=0$. The simulator applies the encoded idle with $ZZ$ coupling and $T_1/T_2$ damping, then decodes and samples asymmetric readout.
- **Selected CI.** Entropy and support use only in-sector shots. The verifier diagonalizes $H$ in the span of distinct retained determinants. The matched controls rank candidates by absolute Epstein-Nesbet contributions or draw determinants uniformly without replacement.

## Hardware records

Use the reference ledger's `config.calibration` as a template. Supply physical qubits in layout order, relaxation times in microseconds, directional readout probabilities, and signed $ZZ$ rates in radians per microsecond. [Calibration schema example](artifacts/preflight_ledger.json)

```sh
python scripts/run_benchmark.py prepare --qubits 8 --calibration calibration.json --output runs/device
```

Record the ledger and workload digests before submitting both OpenQASM programs. Keep the registered shot count, physical layout, and idle between the barriers. Export the ordered shots with `q[0]` on the left and leading zeroes intact.

The importer takes `ledger_sha256`, `workload_sha256`, and `arms`. Each arm (`entropy` and `unregularized`) holds its provider `job_id` and a `bitstrings` array. The job IDs are operator-supplied provenance. [Shot-record schema example](artifacts/raw_shots.json)

Fill in the recorded digests for `LEDGER`, `WORKLOAD`, and `RECEIPT`.

```sh
python scripts/run_benchmark.py complete --output runs/device --shots-file records.json --ledger-sha256 LEDGER --workload-sha256 WORKLOAD
python scripts/run_benchmark.py verify --output runs/device --ledger-sha256 LEDGER --workload-sha256 WORKLOAD --receipt-sha256 RECEIPT
```

The verifier runs in a separate process and recomputes the metrics from the ledger and shot record. SHA-256 commitments use compact, sorted UTF-8 JSON with the digest field omitted. The raw-shot sidecar hashes the original shot bytes. Save the receipt digest independently with the pre-run digests.

[Citation metadata](CITATION.cff) · [MIT License](LICENSE)

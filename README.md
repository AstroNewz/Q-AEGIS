# Q-AEGIS

Ishan Narayan Shukla, Department of Computer Science & Engineering, IIIT Manipur

<!-- BEGIN REFERENCE ABSTRACT -->

Q-AEGIS fits local SU(2) frames for calibrated idle noise, trains exchange circuits in a fixed magnetization sector, and verifies selected-CI benchmarks from hashed shot records. The seeded 8-qubit simulation retained 43 distinct determinants with entropy regularization and 35 at $\beta=0$.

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

The frustrated reference uses seed 418, `synthetic-v1` calibration, and a 70-determinant spin sector. CI gaps are relative to the exact sector ground energy of -3.025776846730 exchange units. [Sealed receipt](artifacts/postflight_receipt.json)

| Metric | Entropy ($\beta=0.65$) | Control ($\beta=0$) |
| --- | ---: | ---: |
| In-sector shots | 113 / 256 | 114 / 256 |
| Distinct determinants | 43 | 35 |
| Shannon entropy (nats) | 3.471729868065 | 3.295888046872 |
| Sampled CI gap | 0.008999905202 | 0.012414544429 |
| PT2-ranked CI gap | **0.000086887105** | **0.004146790589** |
| Uniform CI mean gap | 0.653740119932 | 0.848271788046 |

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
python scripts/run_benchmark.py run --model frustrated --qubits 8 --shots 256 --seed 418 --output runs/reference-418
python scripts/run_benchmark.py verify --output runs/reference-418
python scripts/generate_figures.py --receipt runs/reference-418/postflight_receipt.json --output-dir runs/reference-418/figures
```

Verification prints the receipt digest.

<!-- BEGIN REFERENCE VERIFICATION -->

```text
receipt SHA-256 59f4cf7e1285314daea09f2e2c94549c33afa9249407b4e2e05604530d7df9f5
```

<!-- END REFERENCE VERIFICATION -->

Regenerate the published plots and README values with `python scripts/generate_figures.py --readme README.md`.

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

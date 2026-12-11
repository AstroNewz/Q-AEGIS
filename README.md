# Q-AEGIS

Autonomous Decoherence-Free Subspace Discovery, Entropy-Regularized Quantum Sampling, and Cryptographically Verified Hardware Benchmarking

Ishan Narayan Shukla

Department of Computer Science & Engineering, IIIT Manipur

Q-AEGIS benchmarks determinant sampling for synthetic frustrated Heisenberg chains and an effective [2Fe-2S] spin model. Each run fixes the model, calibration, seeds, and budgets before fitting the circuits. The verifier builds the energy estimates and classical controls from the recorded measurements.

## Reproduce the reference run

Use Python 3.12 in a virtual environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest
python scripts/run_benchmark.py run --output runs/reference
python scripts/run_benchmark.py verify --output runs/reference
python scripts/generate_figures.py --receipt runs/reference/postflight_receipt.json --output-dir runs/reference/figures
```

The committed run uses synthetic calibration and density-matrix simulation. The archive contains its ledger, OpenQASM circuits, ordered shots, and receipt. [Reference artifacts](artifacts/)

This command regenerates the figures and results section from the sealed receipt.

```sh
python scripts/generate_figures.py --receipt artifacts/postflight_receipt.json --output-dir assets --readme README.md
```

<!-- BEGIN REFERENCE RESULTS -->

The reference run uses 8 qubits, a 70-determinant sector, 256 shots per arm, and seed 418. Mean modeled Pauli overlap changes from 0.7452 to 0.8182. The exact sector ground energy is -3.02578 in exchange units.

| Arm | In-sector shots | Determinants | Entropy (nats) | Sampled CI gap | PT2 gap | Uniform mean gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entropy-regularized | 113 | 43 | 3.4717 | 0.00900 | 0.00009 | 0.65374 |
| Unregularized | 114 | 35 | 3.2959 | 0.01241 | 0.00415 | 0.84827 |

![Per-qubit Pauli overlap for the identity and optimized frames](assets/frame_survival.png)

![Dimension-matched selected-CI energies and sampling diversity](assets/sampling_benchmark.png)

The energy axis uses a symmetric log scale to display small gaps and zero. The uniform control uses 64 draws per dimension. Its whiskers mark the empirical 5th and 95th percentiles.

<!-- END REFERENCE RESULTS -->

## Methods

- **Spin models.** Both models use isotropic spin-$1/2$ exchange, $H = \sum_{ij} J_{ij}\,\boldsymbol{\sigma}_i \cdot \boldsymbol{\sigma}_j/4$. The frustrated chain has alternating nearest-neighbor exchange and antiferromagnetic next-nearest-neighbor exchange. The [2Fe-2S] model uses a synthetic four-site exchange core with an optional spin tail. Exact diagonalization provides the ground-state reference in the registered magnetization sector. The sector uses $S_z=0$ for even lengths and $S_z=1/2$ for odd lengths.
- **Frame search.** A SciPy optimizer fits local rotations $U_i=\exp(-i\,\mathbf{r}_i\cdot\boldsymbol{\sigma}/2)$ to maximize mean Pauli overlap on the encoded logical $XY$ plane. Each qubit is scored with maximally mixed spectators. Independent $T_1/T_2$ damping gives local contractions $e^{-t/T_1}$ along $Z$ and $e^{-t/T_2}\prod_j\cos(t\,\omega_{ij})$ in the transverse plane when the idle includes $ZZ$ crosstalk. The optimizer can tilt the plane toward $Z$ when longitudinal retention is stronger. Finite relaxation makes these planes approximately protected.
- **Sampling.** Both arms fit the same number-preserving exchange circuit from the same seeded parameters. The exact statevector loss is $\langle H\rangle + \lambda_S\langle S^2\rangle - \beta H_{\mathrm{Shannon}}(p)$, with $p$ taken in the computational basis before noise. The control sets $\beta=0$. The simulator encodes, applies the calibrated idle, decodes, and applies asymmetric readout. The arms share the sampling seed. Entropy in the receipt is empirical Shannon entropy over shots retained in the registered sector.
- **Controls.** Each arm is diagonalized in its set of distinct retained determinants. The classical selected-CI control grows from the lowest diagonal determinant by absolute Epstein–Nesbet PT2 contributions and uses the same final dimension. The random control draws the same number of distinct determinants uniformly from the same sector. Its intervals are empirical quantiles across seeded draws. All energies come from projected $H$ and use the model's exchange units.

## Hardware workflow

Supply a calibration JSON with the same fields as `config.calibration` in the reference ledger. Use one entry per circuit qubit in layout order, relaxation times in microseconds, conditional readout probabilities, and signed $ZZ$ rates in radians per microsecond. Record the backend and calibration identifier for that layout.

```sh
python scripts/run_benchmark.py prepare --qubits 8 --calibration calibration.json --output runs/device
```

Save the printed ledger and workload digests before submission. Submit both `.qasm` programs to the selected backend with the registered number of shots per arm. Preserve the physical layout and scheduled idle between the two barriers. Export ordered measurements with `q[0]` on the left and leading zeroes intact.

The importer accepts a UTF-8 JSON record with this shape. Populate each `bitstrings` array with the full sequence for its arm.

```json
{
  "ledger_sha256": "<ledger digest>",
  "workload_sha256": "<workload digest>",
  "arms": {
    "entropy": {"job_id": "<provider job ID>", "bitstrings": ["<shot>"]},
    "unregularized": {"job_id": "<provider job ID>", "bitstrings": ["<shot>"]}
  }
}
```

```sh
python scripts/run_benchmark.py complete --output runs/device --shots-file records.json --ledger-sha256 LEDGER --workload-sha256 WORKLOAD
python scripts/run_benchmark.py verify --output runs/device --ledger-sha256 LEDGER --workload-sha256 WORKLOAD --receipt-sha256 RECEIPT
```

`complete` runs the verifier in a separate Python process and publishes the receipt after validation. The verifier checks circuit and shot bindings, then recomputes the metrics from the ledger and bitstrings. JSON commitments hash the compact, sorted UTF-8 encoding of the document with its `sha256` field omitted. The shot sidecar hashes the exact imported bytes. Retain the receipt digest independently along with the pre-run digests for later verification. Hardware job IDs are operator-supplied provenance.

See [`CITATION.cff`](CITATION.cff) for citation metadata. The software is released under the [MIT License](LICENSE).

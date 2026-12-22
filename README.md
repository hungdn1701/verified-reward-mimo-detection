# Verified-reward detector selection for one-bit QPSK MIMO

Code, trained checkpoints and evaluation records for the paper

> H. N. Dang, Q. D. Do, and T. D. Phuong, "Verified-reward training for syndrome-guided detector
> selection in one-bit QPSK MIMO under imperfect CSI," *Journal on Wireless Communications and
> Networking*, 2026. https://doi.org/10.1186/s13638-026-02705-7

A DQN policy picks one of five detector/decoder configurations for each packet from
receiver-observable quantities. Training rewards a packet only when the outer CRC verifies it.

## Contents

| Path | What it holds |
|---|---|
| `src/dqn_mimo/` | Channels, one-bit front end, detectors, BP decoder, CRC, environments, analysis code |
| `configs/jwcn_r1/` | Protocol, evaluation plan, analysis plan and render plan, each with its SHA-256 |
| `scripts/` | Training, evaluation, verification, analysis, and table and figure generation |
| `results/.../raw/` | 18 trained checkpoints (6 variants, 3 seeds) and their training traces |
| `results/.../aggregate/` | One summary per evaluation run (1,392 runs) |
| `results/.../manifests/` | Command, seeds, package versions and file hashes of each run |
| `results/.../paper_assets/` | Statistical analysis and the rows selected for the paper |
| `reference_outputs/` | Figures 2–6 and three generated table bodies, as used in the paper |

`results/...` stands for `results/jwcn_r1/jwcn-r1-p0-v1`.

The per-packet records of the 1,392 evaluation runs take 2.8 GB unpacked. They are attached to the
[v1.0.0 release](../../releases/tag/v1.0.0) as `jwcn-raw-evaluation-packets.tar.gz` (98 MB). You only
need them to repeat the statistical analysis from individual packets.

## Setup

The experiments ran on Linux with Python 3.11.9 and the versions in `requirements-lock.txt`.

```bash
git clone https://github.com/hungdn1701/verified-reward-mimo-detection.git
cd verified-reward-mimo-detection
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest -q
```

Run the scripts from a clean git clone: they record the commit and stop if the working tree has changes.

## Rebuild the tables and figures

```bash
python scripts/generate_jwcn_r1_manuscript_assets.py --write-assets
python scripts/compare_with_reference.py
```

This reads the stored analysis, writes to `paper/`, and compares each file with `reference_outputs/`.
Table bodies must match byte for byte. PDF bytes also depend on the matplotlib and font versions, so a
different PDF hash alone does not mean different data. To run the generator again, delete `paper/` first.

## Repeat the analysis from the packet records

Download the archive from the release, then:

```bash
tar -xzf jwcn-raw-evaluation-packets.tar.gz
python scripts/verify_jwcn_r1_evaluation_matrix.py --evidence-repo-root "$PWD"
python scripts/analyze_jwcn_r1_evaluation_matrix.py --evidence-repo-root "$PWD"
```

The first command checks all 1,392 runs against their manifests. The second recomputes the endpoints,
intervals and tests, and prints a summary without writing files.

The printed `report_sha256` will not equal the stored one, because the report includes the commit of the
repository that made it and floating-point rounding varies between machines. In our check on a second
server, every value agreed with the stored analysis to a relative difference below 1e-8.

## Run a policy or train a new one

```bash
python scripts/run_jwcn_r1_evaluation.py --help
python scripts/run_jwcn_r1_training.py --help
```

| Variant | Policy in the paper |
|---|---|
| `v8` | DQN-V8: CRC-16 verified reward and verified history |
| `v8r` | DQN-V8r: verified reward, syndrome history |
| `s8c` | DQN-S8c: syndrome reward and syndrome history |
| `crc6`, `crc8` | DQN-CRC6, DQN-CRC8: as DQN-V8 with a shorter CRC |
| `load_mixed` | DQN-Load: trained on several user loads |

## Notes on the records

- Run records are unchanged, so their hashes still hold. They therefore contain the directory names of
  the machine that ran the experiments, and `git_commit` values that refer to the private development
  repository.
- Labels such as `R1.5` or `R2.3` in the plans and file names are identifiers of analysis groups.
- `smoke_train_v8_seed0_20260825` is a 64-step pipeline check that the tests use as a fixture. It is not a
  trained policy and supports no result in the paper.
- Code that the paper does not use was left out of this release.

## Licence and citation

Code: MIT, see `LICENSE`. Data in `results/`, `reference_outputs/` and the release archive: CC BY 4.0.
Please cite the paper; `CITATION.cff` has the details. Questions: hungdn@ptit.edu.vn

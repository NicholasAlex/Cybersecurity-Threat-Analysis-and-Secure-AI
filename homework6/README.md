# HW6 — Malware Classification, Federated Learning under Differential Privacy

Extends HW5's federated pipeline with differential privacy. HW5's files are
unchanged except for the DP hooks noted below, so `--dp none` reproduces the
HW5 numbers exactly.

## Setup

```bash
pip install torch numpy matplotlib "flwr[simulation]" opacus   # Python >= 3.11
```

## Datasets

| Dataset | Location | Samples | Role |
|---|---|---|---|
| CAPE sandbox traces (from the midterm / HW5) | `data/dataset.json`, `data/labels.csv` | 5 labelled, 3 families | secondary, reproduces HW5 |
| Malware API Call Dataset (mal-api-2019) | `data/public/mal-api-2019.zip`, `data/public/labels.csv` | 7,107 (6,635 with >= 50 calls), 8 families | primary, privacy-utility sweep |

mal-api-2019 is the public benchmark of F. O. Catak and A. F. Yazi,
"A Benchmark API Call Dataset for Windows PE Malware Classification",
arXiv:1905.01999, 2019. It is distributed on IEEE DataPort and at
https://github.com/ocatak/malware_api_class (the two files above are copied
unchanged from that repository). `data/public/api_vocab.json` is generated from
it by `python3 build_public_vocab.py`.

## Run

```bash
python3 build_vocab.py --data data/dataset.json --out data/api_vocab.json
python3 build_public_vocab.py

# no DP -- reproduces HW5
python3 run_simulation.py --partition iid --n-seeds 5

# a single DP configuration
python3 run_simulation.py --partition iid --optimizer sgd --lr 0.01 \
        --dp central_server --epsilon 8 --n-seeds 5

# the headline privacy-utility sweep (public dataset -> results/dp_sweep_public_iid.json)
python3 run_dp_sweep.py --dataset public --partition iid --n-seeds 3

# the same sweep on the CAPE data (stays at chance, see "Known result")
python3 run_dp_sweep.py --partition iid --n-seeds 3
```

## Mechanisms

| `--dp` | Mechanism | Noise added | Trust model | Unit protected |
|---|---|---|---|---|
| `none` | plain FedAvg (HW5) | none | — | — |
| `central_server` | clip + noise at server | server, 1x/round | trusts server | client |
| `central_client` | clip at client, noise at server | server, 1x/round | server sees clipped only | client |
| `local` | clip + noise at client | each client | trusts nobody | client |
| `dpsgd` | Opacus per-example clipping | each SGD step | — | sample |

## Files added or changed vs HW5

- `dp.py` — **new**. Mechanisms, noise calibration, RDP accounting.
- `server.py` — added `CentralDPFedAvg` (clip → average → noise).
- `client.py` — local DP and client-side clipping in `fit()`; DP-SGD hook.
- `model.py` — `_make_optimizer` (adam/sgd), optional Opacus in `train_epochs`.
- `run_simulation.py` — `--dp --epsilon --delta --clip --optimizer` flags.
- `run_dp_sweep.py` — **new**. Sweeps epsilon across mechanisms.

## Known result

On the CAPE data the no-DP federated baseline is already at chance (0.32 vs
0.33 random), so every DP point sits at chance too. `run_dp_sweep.py` prints a
warning when it detects this. The meaningful privacy-utility curve requires the
larger public dataset (mal-api-2019, see "Datasets" above).

## Note on Flower's built-in DP wrappers

`DifferentialPrivacyServerSideFixedClipping` and its client-side counterpart
crash with `ZeroDivisionError` when a client submits an exactly-zero update
(`clip_inputs_inplace` computes `min(1, C/norm)` with no zero guard). That case
occurs here once DP noise collapses the model. `CentralDPFedAvg` implements the
same mechanism with the guard in place.

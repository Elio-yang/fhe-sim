# Matched CKKS products, scaling and switch experiments

These data back the [ACM course report](../../acm-template/main.pdf). The [earlier grid and tile studies](../gemm_placement/README.md) isolate communication. The matched product study here charges the local kernels, collectives, and any two-component output restoration. All matrix latency figures are model projections.

## Reproduce

With the simulator environment active, run from the repository root after generating the [bootstrap fits](../critical_path/README.md).

```sh
python -m experiments.gemm_system
python -m experiments.scaling_policies
python -m experiments.matrix_capacity
python -m experiments.switch_service
python -m experiments.finite_slots --workers 3
make plots
make course
```

| CSV | Rows | Interpretation |
|---|---:|---|
| [plans](plans.csv) | 669 | All native plans at 1, 2, 4, and 8 GPUs. Rates and owner order are recorded with each plan. |
| [best](best.csv) | 96 | Each family's minimum time at each product, width and GPU count. Speedup divides that family's one-GPU minimum by this time. |
| [program_scaling](program_scaling.csv) | 76 | Nineteen workloads at 1, 2, 4 and 8 GPUs, each replayed with Expanded and with switch offload and ring fallback. Four workloads also have published B200 times. |
| [matrix_scaling](matrix_scaling.csv) | 1,024 | Eight coefficient products, four GPU counts, eight link rates, two fabrics, and fixed or selected placement. The distributed time is retained even when local restoration wins. |
| [links](links.csv) | 972 | Six fabrics at nine per-GPU bus rates. Eight-GPU coefficient grids or restoration orders and the fastest paired plan. |
| [sensitivity](sensitivity.csv) | 432 | Three plaintext–ciphertext widths with 72 cases each, and 216 square ciphertext–ciphertext cases. Ratio above one favors coefficients. |
| [memory](memory.csv) | 224 | Per-GPU allocation across degree, ranks, limb count, operand visibility and representation. The 160 GiB threshold assumes runtime reservations. |
| [cluster](cluster.csv) | 60 | Serialized local scatter, correction, remote scatter and peer rounds for square order 8,192. Rails are independent. |
| [service](service.csv) | 184 | Bootstrap controls and switch service limits for admission, tags, recirculation, banks and arithmetic. |
| [slots](slots.csv) | 24 | Independent finite-credit simulations for the 24 MiB logical scatter. Compare a pool to the unlimited case at the same skew. |

## Reading Figures 7–9 and 14

[scaling_policies.py](../../experiments/scaling_policies.py) replays the workload graphs after loading the original Expanded bootstrap calibration. Figure 7 uses the original best plans and now includes 2,048 columns. The labels above Figure 8 show time saved, computed as 100 times one minus the alternative latency divided by the reference latency at the same eight ranks. Bar height is a different quantity, the one-GPU time divided by the eight-GPU time.

* **Programs.** [Cerium Table 1](https://arxiv.org/pdf/2512.11269#page=11) reports B200 times for bootstrapping, ResNet-20, BERT-Base and Llama-3-8B. Their measured bars use published one-GPU denominators. Both modeled bars use the same one-GPU simulated time per workload. The replay keeps placement fixed, replacing the NVLS choices with an assumed 3 µs switch plus ring fallback. The two bootstrap endpoints were used in calibration. Empty measurement fields indicate workloads with no matched measurement in that table.
* **Matrix products.** Figure 8c uses only the Expanded fabric, the same square problem and a single coefficient one-GPU time for each product. Fixed splits the inner dimension and restores CT×CT locally. Selected minimizes time across admissible grids for PT×CT and the two restoration orders for CT×CT. Neither bar uses a measured Cerium time. At one rank both policies coincide. Figure 9b uses the corresponding 721.8 GB/s plans. It normalizes injected bytes, kernel HBM traffic and elapsed time separately. These quantities have different units.
* **Order sensitivity.** Figure 14 compares forced distribution against local restoration. The signed saving is 100 times one minus distributed_ms divided by total_ms on each fixed CT×CT row. At 80 GB/s distribution changes time by +1.46%, +0.89% and −2.73% at 2, 4 and 8 GPUs, respectively. Selected placement avoids those first two regressions. All rates are modeled per GPU with fixed startup costs.

## Comparison boundary

The matched experiment uses degree 8,192 and two 28-bit primes stored in 32-bit words. Each rank starts with its share of an encrypted right operand and weights in the chosen layout. Output has two components and the same logical row owners before rescaling. The two-encrypted-operand case is square and uses complementary orientations. Each implementation returns its native representation. Provisioning, input conversion, later slot conversion, decryption, noise growth and application accuracy are outside this comparison.

The [event model](../../simfhe/workloads/gemm_system.py) uses per-batch rooflines with a 4.631 µs intercept, 4.14 TB/s HBM, 16 raw FP64 TFLOP/s for the two digit products and four trillion modular operations per second. The experiment driver supplies the reference policy of up to four uses per operand read and cached slot keys. The lower-level Rates constructor defaults to no reuse. The [slot counters](../../simfhe/workloads/slot_cost.py) model rotations, multiply–accumulates and relinearization. A real linear map permits two independent real columns per complex slot. The [packing transpose](../../simfhe/workloads/transpose_plan.py) charges a rotation per vector, including the identity. A pairwise AllGather represents each bidirectional peer transfer.

Times in these CSVs use the suffix in the field name. Operand and partial storage are bytes. HBM and sent columns are GiB and MiB per rank, respectively. The latter sum network payload across calls, including forwarding. HBM counts kernel accesses and excludes network DMA. The per-GPU peak allocation uses a specified panel schedule in [matrix_capacity.py](../../experiments/matrix_capacity.py), independent of the batched timing model. Capacity varies the order and degree together. The timing extrapolation holds both at 8,192.

## Independent checks

The tests check small integer matrix identities, the distributed transpose map and partners, restoration traffic, slot and coefficient memory, the hierarchical schedule and finite aggregation credits. These checks do not certify an encrypted implementation, a precision target, a multi-server transport or a switch implementation. The raw switch service sweep is separate from finite-credit packet replay. The 1 GHz rate and area proxies have no post-layout timing validation.

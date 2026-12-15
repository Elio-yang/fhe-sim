# Isolated matrix stages and application experiments

For the comparison through two-component ciphertext output, including local execution, transpose communication and relinearization, see the [matched product study](../gemm_system/README.md). The raw exchange and tile overlap experiments here use a shorter boundary.

These experiments distinguish the local representation of an operand, the logical partial output, the physical traffic per rank, and the portion of service that delays completion. Read [the main reproduction notes](../critical_path/README.md) for the common calibration and build order.

## Files and units

| Output | Generator | Meaning |
|---|---|---|
| [exchange.csv](exchange.csv) | `python -m experiments.gemm_placement` | 1,293 placement and message-size cases. Counts per rank before rescaling. The aggregate logical buffer is independent of the number of collective calls. |
| [blocking.csv](blocking.csv) | Same command | Twelve local BSGS layouts varying block width and output blocks packed per ciphertext. The owner is a token group for this isolated sweep. |
| [grid.csv](grid.csv) | `python -m experiments.matrix_grid` | 256 combinations of matrix shape, token width, GPU grid, packing and fabric. The simulation charges input replication and output reduction, with equal initial and final ownership. |
| [overlap.csv](overlap.csv) | `python -m experiments.gemm_overlap` | 684 base schedules with one or two live communication buffers. Each also has half-startup and half-transfer replays on the same graph. |
| [phases.csv](phases.csv) | `python -m experiments.app_phases` | Application scope totals for BERT, Llama prefill and ResNet. Byte counters cover all calls. Time follows the full application's critical path. |
| [chunking.csv](chunking.csv) | `python -m experiments.app_phases --check-chunks` | Sensitivity of the same applications to 1, 4, 8 or 16 stream chunks. |
| [runtime.csv](runtime.csv) | `python -m experiments.simulator_cost` | Median local wall time for graph construction, scheduling and a second scheduling pass. The stored measurements used an Apple M2. |

Bytes, binary MiB/GiB, microseconds and decimal GB/s are used as indicated by column names. A counterfactual can shift the critical path between scopes. An individual phase can have a negative time saving even if the complete application improves. Sum durations before computing a percentage.

## Scope of the comparison

The inner-dimension experiments assume prearranged operands, one common key, two active RNS primes and canonical 28-bit residues in 32-bit words. They use a ring degree of 8,192 and eight ranks. For the matched comparison each rank initially holds 1,024 inner coordinates. Every rank finishes with one eighth of the output rows. The separate encrypted-weight experiment in [matrix.csv](../switch_budget/matrix.csv) changes the orientation, degree, dimensions and output ownership, and should be read separately.

Slot packing uses pre-shifted diagonals. At block width 1,024 each ciphertext holds four columns of 1,024 real values or eight columns paired as real and imaginary parts. The latter only gives two independent answers for a real linear map. The counts assume local availability of evaluation keys, including the auxiliary primes required for switching. In the encrypted-left variant a local giant subtotal is relinearized before rotation. The plain operand footprint assumes full-width plaintext polynomials with no compression.

For coefficient packing, the clear-left case reduces two arrays, the fixed-width mask and the body. The encrypted-left and encrypted-right case uses only the square degree-sized construction with complementary input orientations. Its four planes still require homomorphic transposes and conversion into a reusable output. The isolated experiment stops at the raw output exchange. These counts cannot support an end-to-end claim for coefficient-packed transformers.

The grid model preplaces the same number of dense plaintext weights per rank. The input ranks within a grid column gather disjoint K bands before the row groups reduce partial products. The slot backend chooses a common power-of-two tile width dividing the initial and final row bands. Its physical uncompressed weight layout can differ from dense coefficient storage. For both grid layouts the two communication stages are serialized, with groups on independent ports. The grid experiment does not estimate GEMM time.

For tile pipelining, a compute event's duration is proportional to its share of output strips. Total production time is an independent 1, 3, or 10 ms assumption. The network model charges every ReduceScatter and its selected protocol. The producer writes directly into the transfer buffer. Workspace excludes resident inputs, evaluator temporaries, and the consumer's final output. A double-buffered execution waits for reuse of the same buffer two calls earlier. For equal tiles the scheduler is checked against the two-stage pipeline recurrence. The best tile is a minimum over the stated samples.

## Checks

`tests/test_matrix_algebra.py` checks negacyclic Toeplitz multiplication and raw modular products. `tests/test_slot_gemm.py` checks the packed rotations against direct matrix products. `tests/test_gemm_placement.py` checks the paired-slot identity, owner alignment, full and tail messages, grid participation, cross-backend byte counts and buffer reuse. The algebra is checked on noiseless small integers. This is not a cryptographic parameter or numerical-precision validation.

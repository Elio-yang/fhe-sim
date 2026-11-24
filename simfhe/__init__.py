"""SimFHE: an analytical model of the compute and memory cost of CKKS FHE.

Layers, bottom to top:

- ``params``, ``perf_counter``: parameters and the cost counters every operation returns.
- ``poly``: polynomial operations (add, multiply, NTT, automorphism).
- ``evaluator``: ciphertext operations (multiply, rotate, key switching, rescale).
- ``fft``, ``eval_sine``, ``poly_eval``, ``bootstrap``: bootstrapping and its parts.
- ``workloads``: applications and single-operation benchmarks built on the above.
- ``profiler``, ``report``, ``runner``: record call trees and turn them into tables.
"""

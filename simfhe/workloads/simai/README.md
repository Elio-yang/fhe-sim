Plaintext LLM training workloads in SimAI's workload format, copied unmodified from
AICB (https://github.com/aliyun/aicb), commit 23eec3c48ca2d2d93dd888a4c7b22ab4421e782f,
directory workload/simAI/model_workload/. AICB is Copyright (c) 2021 Alibaba Group
and licensed under the Apache License, Version 2.0.

File (sha256):
- G13B-M1-C01_GPT13B_megatron_tp8_pp1_mbs1_A100.txt
  a5373da592bddf18cf2f4e43ea60ac8f113d56fd2e10c0473c3ab57ae9d5ff9f
- G175B-M1-C03_GPT175B_megatron_tp8_pp1_mbs1_A100.txt
  dff8eade21cf4f9252383253a83e213d3447b5329e9ae7dd37e5b6e1d7263eea
- L65B-M1-C05_Llama65B_megatron_tp8_pp1_mbs1_A100.txt
  7686f38c725b64c18965d3795da0ee2995c9106c1e7fb0288c26d8dd63d6ca00
- L7B-M1-C04_Llama7B_megatron_tp2_pp1_mbs1_A100.txt
  366506e956a9fd5d27042dfd2fac3a0691222d27742b636b5bccab66b9a3eeae

Compute times in these files are AICB's A100 numbers (ns). Read by
simfhe/workloads/simai_import.py with SimAI's semantics (SimAI commit
a57d765c5478f319c5f5ab6fdc53f9cc7f461743, astra-sim workload/Workload.cc).
Not copied: the ZeRO-3 files (tp = 1, an older header without all_gpus) and the
sequence-parallel GPT-13B variant (C02; same model as C01).

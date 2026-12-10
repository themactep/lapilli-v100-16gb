# Four V100 16 GB on Linux: Flash-Next, 16 GB sizing and Volta P2P

Measured on four Tesla V100-SXM2 16 GB cards with a native sm_70 build. The machine has 121 GiB of RAM. Its CPU is
an Intel Xeon E5-2697 v2, which has AVX but no AVX2; the AVX1 expert dots below compute a RAM expert when a pack spills
to the host. The measured pack is `Qwen3.8-FN-UD-IQ3_XXS.basalt` from `jesdga/Qwen3.8-Flash-Next-Basalt` (87.6 GB,
51.7 GiB loaded); the 16 GB catalog layouts cover the newer packs.

## The machine

| | |
|---|---|
| GPUs | 4 x Tesla V100-SXM2 16 GB, compute capability 7.0 |
| Topology | NVLink pair 0-1 and 2-3; every ordered pair reports `OK` in `nvidia-smi topo -p2p r` |
| IOMMU | `intel_iommu=on iommu=pt` |
| CPU | Intel Xeon E5-2697 v2 (AVX, F16C; no AVX2, no AVX-512) |
| RAM | 121 GiB |
| Software | CUDA 12.9, gcc-14, CMake 4.2.3, make |
| Power limit | 300 W per card |
| Version | v0.12.0-v100.2, `sm_70` |

## Build

```sh
CC=gcc-14 CXX=g++-14 cmake -S . -B build70 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DBUILD_TESTING=ON -DBASALT_MODELS="qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build70 -j24
```

CUDA 12.9 rejects gcc-15, so the host compiler is pinned to gcc-14. The `mmq` instances are expensive to compile at
`sm_70`: on v0.11 the 15 that the new headers invalidated took about 55 minutes each in `ptxas` on this 24-thread
Xeon, and a targeted engine, bench and tests build took about two hours. The v0.12 build from those objects took about
80 minutes; the earlier build's objects took seconds each.

## The command

```sh
bin/basalt-bench --model Qwen3.8-FN-UD-IQ3_XXS.basalt \
  --gpu 0,1,2,3 -p 32768 --depth-decode 32 --spec 2
```

Everything else is the engine default. The first start loads the weights in about 140 to 165 s.

## What the four cards do

All 24,576 routed experts stay on the GPUs (the 1K run; the other prompts move a few dozen between the tiers):

| Place | Experts | VRAM |
|---|---:|---:|
| CUDA0 expert cache | 1,511 | 2.9 GiB |
| Peer GPU 1 | 7,183 | 13.6 GiB |
| Peer GPU 2 | 7,755 | 14.8 GiB |
| Peer GPU 3 | 7,755 | 14.8 GiB |

The log line that confirms it is `GPU-only experts: all 24576 are on the GPUs`. The cache is smaller than on one card
because CUDA0 keeps its 4,096-token prompt buffers beside the cache instead of borrowing them: on this pack every
expert stays on the cards, so a borrowed slot would hold none. `--peer-exclusive` takes one tier card, so it is not
used at four.

## Results

Medians are not available; each cell is one cold run, measured by `basalt-bench`, at 300 W per card. These are the
earlier build's numbers; the v0.11 retest is below.

| Prompt | Prompt reading | Writing, 32 tokens | Drafts accepted |
|---|---:|---:|---:|
| 1K (1,069 tokens) | 227 t/s | 33.6 t/s | 13 of 18 |
| 8K (8,353 tokens) | 270 t/s | 33.8 t/s | 14 of 17 |
| 32K (33,323 tokens) | 274 t/s | 31.7 t/s | 14 of 18 |

The 32K prompt completed without an out-of-memory error. The decode hit path reported 100% cache hits; 75% of the
routed experts were read by the GPU from another GPU or over PCIe.

## 16 GB auto-sizing and the old out-of-memory failure

With a 256 MiB `--vram-reserve-mib`, the prompt path met `prefill gemm: cublasGemmEx f16: cuBLAS status 13`: the
expert cache had grown to the last MiB and the prompt read had no workspace left. The same pack at the default
700 MiB reserve completed 8K and 32K prompts. A serving run now keeps at least 512 MiB free even when
`--vram-reserve-mib` asks for less, and logs the raised value. The default is unchanged at 700 MiB.

## Volta P2P

`peer access: every Volta pair copied byte-exactly` is printed after the start enables every ordered pair and
self-tests a copy with `cudaMemcpyPeerAsync` and with a device-to-device `cudaMemcpyAsync`. A pair whose bytes differ is
disabled again and its copies go through the host. `BASALT_PEER_NO_P2P=1` keeps every pair off.

On v0.11 `build/peer_copy_test` printed `peer_copy_test: every ordered pair is byte-exact`, and the engine start
reported `peer access: 12 of 12 ordered pairs enabled, 12 kept by the copy self-test` on four cards (6 of 6 on three,
2 of 2 on two). `nvidia-smi topo -p2p r` reports `OK` for every ordered pair, and the IOMMU is
`intel_iommu=on iommu=pt`. On the earlier build, the P2P on/off difference was in the noise:

| | P2P on | P2P off |
|---|---:|---:|
| 1K prompt reading | 227 t/s | 227 t/s |
| Writing, 32 tokens | 33.6 t/s | 33.5 t/s |

The peer copies are not the bottleneck at this expert layout.

## A CPU without AVX2

The AVX1 traits table covers the expert formats these packs use: NVFP4 and Q8_0, Q4_K/Q5_K/Q5_1, and IQ2_XXS/IQ2_XS/
IQ1_M. The K-quant and IQ2/IQ1 rows use the reference dequantizers, so they are correct but slow; the `iq128` kernels
cover IQ3/IQ4/Q2_0. This host can therefore compute an expert in RAM, which the 16 GB layouts below rely on. The old
GPU-only refusal is gone for an AVX1 CPU; the placement check still stops the start if the layout names more cards
than the server sees.

The Qwen4 verify's router warm (`cpu_warm`) had an AVX2/FMA target and was called on every CPU; it now dispatches to a
scalar path when `cpu_avx2_ok()` is false, so the Qwen4 verify runs on this AVX-only Xeon instead of faulting.

## v0.11 retest (build `1d75e1eb`)

The branch was rebased onto v0.11.0-v100.1 and the same pack was measured again on one, two, three and four cards.
Each cell is one cold run at 300 W per card. The single-card runs used GPU 2, which was idle; GPU 0 carried a 308 MiB
ComfyUI allocation. `--gpu-mode peer` is required with more than one card on this build.

### Single 16 GB card (Test A)

| Run | Command | Prompt reading | Writing, 32 tokens | Note |
|---|---|---:|---:|---|
| A1 | defaults, 8K | 791 t/s | 20.4 t/s | |
| A2 | 32K, `--kv int8 --kv-resident 32768 --ram-reserve-mib 10240` | 1,130 t/s | 23.2 t/s | |
| A2 no resident | 32K, `--kv int8 --ram-reserve-mib 10240` | 1,155 t/s | 20.3 t/s | no OOM at 32K |
| A3 | 8K, `--vram-reserve-mib 256` | 818 t/s | 24.4 t/s | logged the 512 MiB warning |

No run printed `mmq: out of memory` or `prefill gemm: cublasGemmEx f16: cuBLAS status 13`. A3 logged
`--vram-reserve-mib 256 leaves too little for a prompt read: 512 MiB stay free` and completed. At 32K,
`--kv-resident 32768` is not required on this build; at the community command's 262144 context it is: the resident KV
line showed 1.0 GiB in VRAM (32 KiB a cell) and the weights take 13.2 GiB, so the whole 8 GiB KV does not fit.

The original community command (run on GPU 2) started in 152.9 s with `expert cache 2974 slots, 5.69 GiB of VRAM`,
`RAM 61.59 GiB free, guard 10.00 GiB`, `placed ram 38.5GiB ... cuda2 13.2GiB`, and `kv 1.0GiB cuda2 solo=262144`.
A 1,899-token request read at 685.5 t/s and wrote 32 tokens at 27.9 t/s (29 of 34 drafts accepted). It logged
`warning: image encoder: refused: the in-engine image encoder needs one GPU's expert cache with a prompt lend region`,
because the prompt path allocates its own buffers on a 16 GB card instead of borrowing cache slots.

### The 1-, 2- and 3-card tiers

| Cards (nvidia-smi) | Mode | Prefill, 8K | Writing, 32 | VRAM / peer / RAM | Self-test |
|---|---|---:|---:|---|---|
| 1 (GPU 2) | default | 791 t/s | 20.4 t/s | 13.2 GiB GPU, 38.5 GiB RAM (serve) | n/a |
| 2 (GPU 2,3) | peer | 833 t/s | 39.0 t/s | 9.5 / 14.6 / 22.7 GiB | 2 of 2 |
| 3 (GPU 1,2,3) | peer | 882 t/s | 57.2 t/s | 9.5 / 29.4 / 7.9 GiB | 6 of 6 |
| 4 (GPU 0,1,2,3) | peer | 307 t/s | 31.1 t/s | 9.2 / 37.6 / 0.0 GiB | 12 of 12 |
| 4, `--spec 2` | peer | 310 t/s | 28.0 t/s | 8.5 / 38.4 / 0.0 GiB | 12 of 12 |

The four-card prefill is the outlier: 307 t/s against 833 to 882 on two and three cards, while the earlier build read
270 t/s on four. The two- and three-card runs leave 22.7 and 7.9 GiB of experts in RAM, so the AVX1 CPU tier is still
computing rows; the four-card run puts every expert in VRAM and reads the peers' experts over PCIe. This is one cold
run per cell, not an A/B; a controlled repeat would tell whether the all-on-GPU prefill is the cost.

## v0.12 release metrics (`v0.12.0-v100.2`)

The v0.12 base plus the 16 GB commits, measured again with the models on the 8 TB disk. Each cell is one cold run at
300 W per card.

- **Qwen3.6-35B-A3B, two-card split** (`--gpu 2,3 --gpu-mode split --kv int8 -p 8192 --depth-decode 32`): 5,931 t/s
  reading and 161.0 t/s writing; layers 0-18 (10.93 GiB) on the first card, 19-39 (10.87 GiB) on the second. The
  262144 context also fits, at about 12 GiB a card.
- **Qwen4-35B-A3B, one 16 GB card** (the catalog's `settings_16gb`: `--kv int8 --ple-io ram --max-context 8192`): a
  36-token prompt read at 33.2 t/s and 10 tokens written at 24.5 t/s, `cuda0=13.5GiB ram=6.2GiB`; the cold load from
  the disk took 388 s. The same pack at the server's 65536 context runs but leaves too little expert cache: 1.8 t/s.
  The GPTQ pack takes the same layout.
- The Qwen4 verify's router warm had an AVX2-targeted path called on every CPU; it now dispatches to a scalar path
  when the CPU has no AVX2, so the AVX-only Xeon runs the warm instead of faulting with `SIGILL`.
- `peer_copy_test` is byte-exact; the engine kept 12 of 12 ordered pairs. The sm_70 parity tests (`dense_tc`,
  `dense_fused`, `native_grouped`, `moe_ffn`, `iq_avx1`) pass, as do the qwen35 split-plan and catalog tests.

## Dense models

The dense 27B packs now run on V100: the sm_70 build keeps their dense NVFP4 `window_gemm` kernels, and the two-card
layer split holds Qwen3.8-27B, Inkling and DaisyRose across two 16 GB cards. The split is a catalog variant
(`settings_16gb`) and is selected only when the machine has no 32 GB card; the measured 32 GB settings stay the default.
The v0.11 retest did not include a dense pack; the v0.12 release ran the 27B on its two-card split (33.2 t/s writing,
one short prompt) and the pack is present. The Inkling and DaisyRose packs are still the earlier numbers.

## Warnings seen on sm_70

- `this CPU has no AVX-512: the expert kernels run on AVX-1 (no AVX2) (multi-token for the i-quant gate/up rows)`:
  expected on this host. The AVX1 traits table is the vec_dot those rows use; the dedicated AVX2 kernels are skipped.
- `--vram-reserve-mib 256 leaves too little for a prompt read: 512 MiB stay free`: the raised value, logged before the
  run completes.
- `image encoder: refused: the in-engine image encoder needs one GPU's expert cache with a prompt lend region`: on a
  16 GB card the prompt path allocates its own buffers instead of borrowing cache slots, so an image has nothing to
  lend.
- `the n-gram table (...) is on a rotational disk (sdb): --ple-io direct reads it at random and can stall a prompt for
  minutes`: the Qwen4 16 GB layout uses `--ple-io ram`, which locks the table in RAM; the cold load reads it once.

The fused mid-chain is not selected on sm_70: it runs only between the halves of the sm_120 hyper-connection read, so
without that read the unfused kernels run and no warning is logged.

The dense projections' tensor-core path (`dense_tc`) and its two-matrix form (`dense_tc_pair`, the GDN qkv and z in one
launch) run on sm_70: the chunk ring stages with `cp.async` and the integer dots use `dp4a`, so the GDN qkv + z pair no
longer logs a fallback. The whole-tile and one-tile variants stay on sm_90; a single IQ3_S projection still falls back.

## 16 GB catalog layouts

The measured settings stay the default. A machine with only 16 GB cards takes `settings_16gb`/`needs_16gb` from
`serve/models_catalog.py`; a machine with any 32 GB card keeps the measured layout.

| Model | 16 GB layout | Writing, one prompt |
| --- | --- | ---: |
| Qwen3.8-27B | two-card split (`gpu 0,1`) | 33.2 tok/s |
| Inkling, DaisyRose | two-card split (`gpu 0,1`) | 26.2 / 11.9 tok/s |
| Qwen3.6-35B-A3B NVFP4 | two-card split (`gpu 0,1`) | 161.0 tok/s (8K) |
| Qwen4-35B-A3B NVFP4 / GPTQ | one card, int8, `--ple-io ram`, 8K | 24.5 tok/s |
| Flash-Next Q4_K_XL | four-card peer, mmap experts | 1.8 tok/s |
| Hy4-flash | four-card peer, 16 GiB RAM floor | 3.0 tok/s |
| DeepSeek-V4.1-Flash Coder | four-card peer | 2.3 tok/s |
| Gemma 4 26B A4B | one card, RAM experts | 14.2 tok/s |

The 27B, Qwen3.6 and Qwen4 rows are v0.12, 300 W, from the 8 TB disk; the rest are the release that measured them. The
32 GB measured results for Flash-Next are the table under [Results](#results).

Qwen3.6-35B-A3B is the routed-expert pack that takes the two-card split: layers 0-18 and their 4,864 experts on the
first card, layers 19-39 and their 5,376 on the second, 10.9 GiB of weights on each. At 8K it read a prompt at
5,931 t/s and wrote at 161.0 t/s (v0.12); the 262144 context also fits, with the cut growing to about 12 GiB a card.

## Serving

The service used here is [`deploy/lapilli.service`](../../deploy/lapilli.service): four cards, 64K context, the LAN
port, and boot autostart. Install it with `sudo install -m 0644 deploy/lapilli.service /etc/systemd/system/` then
`sudo systemctl enable --now lapilli`.

The model folder is the 8 TB disk's `/mnt/storage/lapilli-v100/models`, symlinked from the repository's `models/`; the
service has a `RequiresMountsFor=/mnt/storage` drop-in so it does not start against an unmounted disk.

It starts with `--reasoning-effort none`. A request that names no reasoning effort runs without thinking, so a coding
harness's routine calls and a summarization request spend their whole output cap on the answer. The web page names an
effort per conversation and is not affected.

For a hard task, name the effort and leave room for both parts:

```json
{"model": "Qwen3.8-Flash-Next UD-IQ3_XXS", "reasoning_effort": "high", "max_tokens": 16384,
 "messages": [{"role": "user", "content": "..."}]}
```

A request with an output cap of 4,096 tokens or less runs without thinking unless it names an effort; an auto-compaction
with a few-thousand-token cap is the case this protects.

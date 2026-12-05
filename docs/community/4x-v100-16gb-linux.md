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

## Build

```sh
CC=gcc-14 CXX=g++-14 cmake -S . -B build70 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DBUILD_TESTING=ON -DBASALT_MODELS="qwen4exp;deepseek41;qwen35;hy4flash;inkling2;gemma4"
cmake --build build70 -j24
```

CUDA 12.9 rejects gcc-15, so the host compiler is pinned to gcc-14.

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

Medians are not available; each cell is one cold run, measured by `basalt-bench`, at 300 W per card.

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

On this machine the self-test passes on all 12 ordered pairs, and the measured difference is in the noise:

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

## Dense models

The dense 27B packs now run on V100: the sm_70 build keeps their dense NVFP4 `window_gemm` kernels, and the two-card
layer split holds Qwen3.8-27B, Inkling and DaisyRose across two 16 GB cards. The split is a catalog variant
(`settings_16gb`) and is selected only when the machine has no 32 GB card; the measured 32 GB settings stay the default.

## Warnings seen on sm_70

- `this CPU has no AVX-512: the expert kernels run on ggml-cpu vec_dot (no AVX2)`: expected on this host. The AVX1
  traits table is the vec_dot those rows use; the dedicated AVX2 kernels are skipped.

The fused mid-chain is not selected on sm_70: it runs only between the halves of the sm_120 hyper-connection read, so
without that read the unfused kernels run and no warning is logged.

The dense projections' tensor-core path (`dense_tc`) and its two-matrix form (`dense_tc_pair`, the GDN qkv and z in one
launch) run on sm_70: the chunk ring stages with `cp.async` and the integer dots use `dp4a`, so the GDN qkv + z pair no
longer logs a fallback. The whole-tile and one-tile variants stay on sm_90; a single IQ3_S projection still falls back.

## 16 GB catalog layouts

The measured settings stay the default. A machine with only 16 GB cards takes `settings_16gb`/`needs_16gb` from
`serve/models_catalog.py`; a machine with any 32 GB card keeps the measured layout.

| Model | 16 GB layout | Short-prompt decode |
| --- | --- | ---: |
| Qwen3.8-27B, Inkling, DaisyRose | two-card split (`gpu 0,1`) | 10.8 / 26.2 / 11.9 tok/s |
| Flash-Next Q4_K_XL | four-card peer, mmap experts | 1.8 tok/s |
| Hy4-flash | four-card peer, 16 GiB RAM floor | 3.0 tok/s |
| DeepSeek-V4.1-Flash Coder | four-card peer | 2.3 tok/s |
| Gemma 4 26B A4B | one card, RAM experts | 14.2 tok/s |

These are one short prompt each, not benchmarks; the 32 GB measured results for Flash-Next are the table under
[Results](#results).

## Serving

The service used here is [`deploy/lapilli.service`](../../deploy/lapilli.service): four cards, 64K context, the LAN
port, and boot autostart. Install it with `sudo install -m 0644 deploy/lapilli.service /etc/systemd/system/` then
`sudo systemctl enable --now lapilli`.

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

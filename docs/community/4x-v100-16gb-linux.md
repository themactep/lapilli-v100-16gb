# Four V100 16 GB on Linux: Flash-Next, 16 GB sizing and Volta P2P

Measured on four Tesla V100-SXM2 16 GB cards with a native sm_70 build. The machine has 121 GiB of RAM. Its CPU is
an Intel Xeon E5-2697 v2, which has AVX but no AVX2, so the engine runs in its GPU-only expert mode (see below).
The pack is `Qwen3.8-FN-UD-IQ3_XXS.basalt` from `jesdga/Qwen3.8-Flash-Next-Basalt` (87.6 GB, 51.7 GiB loaded).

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
  -DBUILD_TESTING=ON -DBASALT_MODELS="qwen4exp;qwen35"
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
because CUDA0 keeps its 4,096-token prompt buffers beside the cache instead of borrowing them: on a GPU-only run a
borrowed slot would hold no expert and no CPU could compute it. `--peer-exclusive` takes one tier card, so it is not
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

The engine's CPU expert kernels need AVX2, and this host has none. Instead of refusing, the start keeps every expert
on a GPU and refuses only if the cards cannot hold all of them:

- the CPU pool is never given an expert (`--prefill-cpu-share` becomes 0, the adaptive tier stays off);
- the prompt path keeps its own 4,096-token buffers, so a prompt never lends cache slots;
- the elastic KV is off, so the KV cannot take an expert's cache slot;
- the placement check stops the start with the count of experts that fit if one would have to run on the CPU.

One card cannot hold the 24,576 experts of this pack on a 16 GB card. Four can. The mode is automatic; there is no
extra flag.

## Not run: dense models

The available Qwen3.8-27B pack is NVFP4 and runs on the sm_120a tensor-core kernels. On a V100 it stops at
`window gemm: occupancy: no kernel image is available for execution on the device`, so the two-card dense layer
split could not be measured here.

## Warnings seen on sm_70

- `this CPU has no AVX-512: the expert kernels run on ggml-cpu vec_dot (no AVX2)`: expected on this host; no expert
  runs on the CPU in the GPU-only mode.

The fused mid-chain is not selected on sm_70: it runs only between the halves of the sm_120 hyper-connection read, so
without that read the unfused kernels run and no warning is logged.

The dense projections' tensor-core path (`dense_tc`) and its two-matrix form (`dense_tc_pair`, the GDN qkv and z in one
launch) run on sm_70: the chunk ring stages with `cp.async` and the integer dots use `dp4a`, so the GDN qkv + z pair no
longer logs a fallback. The whole-tile and one-tile variants stay on sm_90; a single IQ3_S projection still falls back.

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

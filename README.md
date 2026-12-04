# llama.cpp — Inkling 2 Mini and Qwen4 on Vulkan

> **This fork** is based on [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) and adds
> fast **Inkling 2 Mini** and **Qwen4-35B-A3B** inference on the **Vulkan** backend. It was developed and tested on an
> **AMD Radeon Pro V620 (32 GB, RDNA2, RADV)**. Everything below the next horizontal rule is the stock llama.cpp README.

## What this fork adds

- **Inkling 2 support**, ported from upstream (#32217, #32294, #32381, #32429, #32657, #32695), including the looped Mini model.
- **Fused Vulkan kernels for Inkling 2.**
  - A `GGML_OP_INKLING` family that fuses clip, mix, conv+state, gates, rel-mask, loop controllers and SITU.
  - The q|k|v|rel|gate projections are merged.
  - Fused MoE kernels: router (ids + weights), expert scales and combine.
  - KV mega-kernels.
- **DSpark speculative decoding**: `--spec-type draft-dspark`, including drafting across image chunks.
- **Vision** through the `inkling2v` mmproj projector.
- **GPU (backend) sampling**, which stays on the GPU for tool-calling requests until a lazy grammar actually triggers.
- **Prompt-cache reuse** for hybrid recurrent+SWA memory in `llama-server`. Follow-up turns go from ~80 s to ~1.4 s at long context.
- **The relative-position bias as an indexed bias inside flash attention**, adapted from upstream #32740. This avoids a dense mask at long context.

## Performance (Radeon Pro V620, Inkling-2-Mini-UD-Q4_K_XL, 262k ctx, q8_0/q8_0 KV)

| | Prefill | Decode |
|---|---|---|
| Target only, short prompt | – | ~67 t/s |
| DSpark, short prompt | – | 60–90 t/s (depends on draft acceptance) |
| DSpark, 29k-token prompt | ~650 t/s | ~76 t/s |
| DSpark, 224k-token prompt | ~220 t/s | ~36 t/s |

VRAM use with the DSpark draft and the F16 mmproj loaded is about 26.4 GB, plus about 2.6 GB in system RAM.

## Build

```bash
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

## Run

These files go together:
- `Inkling-2-Mini-UD-Q4_K_XL.gguf`: the model.
- `dspark-Inkling-2-Mini-Q8_0.gguf`: the DSpark draft.
- `mmproj-F16.gguf`: the vision projector.

```bash
# On systems with several Vulkan ICDs, pin RADV:
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json

./build/bin/llama-server \
  -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --mmproj mmproj-F16.gguf \
  --spec-type draft-dspark --spec-draft-model dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 3 \
  -c 262144 -b 16384 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -fa on -ngl 99 \
  --parallel 1 --backend-sampling --reasoning on
```

Tips:
- **Keep the micro-batch (`-ub`) at 1024 or lower on a 32 GB card.** At 2048 the compute buffers push VRAM past capacity, and long prompts then hang the GPU ("ring timeout").
- **Leave the V cache at q8_0.** In testing, q4_1 V saved only ~0.9 GB and cut decode speed by 10–15%.
- **`-b 16384` costs no extra memory.** Memory is set by `-ub`.
- **`INKLING_FUSED_MASK=255`** switches back to the old dense-mask attention path for comparison.

Known slow spots:
- The NVFP4 MoE prefill kernels.
- Flash attention in the global layers at very long context.

## Qwen4-35B-A3B

This fork also runs **Qwen4-35B-A3B** (`qwen4exp`) on Vulkan. The architecture has 40 layers: 30 Gated DeltaNet layers and 10 sparse-attention (QSA) layers, plus hyper-connections, a per-layer token embedding (PLE) and one MTP layer.

What was added for it:
- **The upstream graph**, ported from #33626, including the QSA k-pool lightning indexer.
- **Fused Vulkan decode kernels.** These cover the Q8_0 dense weights (attention, DeltaNet projections, shared experts, hyper-connections) and include fused shared-expert gate/up, hyper-connection up/down + RMS norm, GDN conv+SiLU, GDN decode, indexer decode, and `rms_norm * sigmoid * mul`.
- **PLE row prefetch.** The 11.5 GB per-layer embedding stays on the CPU (mmapped). The rows each batch needs are prefetched with `MADV_WILLNEED`, which avoids serial page faults during prefill.
- **A tiled transposed-CONCAT shader**, ported from upstream.
- **MTP fixes.** The draft context gets a KV-only memory for the nextn layer, and rejected drafts can roll back. MTP works but is not faster than plain decode yet, so it is off in the example below.

### Performance (Radeon Pro V620, Qwen4-35B-A3B-UD-Q4_K_XL, q8_0/q8_0 KV)

| | Speed |
|---|---|
| Decode (`llama-bench` tg128) | ~92 t/s |
| Decode through `llama-server` (262k ctx, mmproj loaded) | ~84 t/s |
| Prefill pp512 / pp2048 / pp8192 (`-b 8192 -ub 1024`) | ~1320 / 1590 / 1515 t/s |

The model, the F16 mmproj and a 262k q8_0 KV cache use about 27.8 GB of VRAM. The whole KV cache fits in VRAM up to about 352k context. Each extra 256k of context needs about 4.5 GB.

### Run

```bash
./build/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj mmproj-F16.gguf \
  -ot per_layer_token_embd=CPU \
  -c 262144 -b 8192 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -fa on -ngl 99 \
  --parallel 1 --reasoning on
```

Notes:
- **Keep `-ot per_layer_token_embd=CPU`.** The PLE table is too large to keep in VRAM next to the model.
- **Prefill speed depends on page cache.** It is fastest when enough system RAM is free to hold the PLE shard in the page cache.
- **Decode and batched numerics differ slightly** (KLD ~0.05, the same as upstream). Greedy outputs can therefore differ between batch sizes or with MTP on.
- **`GGML_VK_DISABLE_LFM2_FUSION=1`** turns off the fused decode path for comparison. Decode drops to ~82 t/s.

Known gaps compared with upstream prefill: MoE `MUL_MAT_ID` for K-quants, f32 mat-vec, and RMS_NORM_MUL.

---

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp)](https://github.com/ggml-org/llama.cpp/releases)
[![Server](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[manifesto](https://github.com/ggml-org/llama.cpp/discussions/205) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Abartowski1182%20OR%20author%3Ahipudding%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3A0cc4m%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev branches](https://github.com/ggml-org/llama.cpp-dev/blob/master/README-features.md) / [compile times](https://github.com/ggml-org/llama.cpp-dev/blob/master/README-compile-times.md) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon [In Progress]](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

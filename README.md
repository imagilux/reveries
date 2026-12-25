# Following the white rabbit

**reveries** is an I/O engine for [llama.cpp](https://github.com/ggml-org/llama.cpp). It runs mixture-of-experts models that are several times larger than your GPU's memory.

- The experts stay in RAM, or partly on the SSD. The GPU caches the ones used most.
- Missing experts are copied ahead, while the GPU is still computing.
- The KV cache can stay in RAM too, if the model has sparse attention with an index, and partly on the SSD for chats that are longer than the RAM holds.
- At the start, the engine checks your GPU, RAM and model, and picks sizes that fit.

Example: Mistral 5 Nano (53 GB) on an RX 9070 XT (16 GB) writes 55 tokens per second, or 64 with its draft head. It has room for up to 262,144 tokens, depending on your free RAM. Plain llama.cpp with default settings writes 30 and has room for 4,096.

## Feature set

- **Weight streaming:** the experts stay in RAM or partly on the SSD, and the GPU caches the ones used most (`expert-ram`, `expert-heat`).
- **Predictive expert prefetching:** missing experts are copied while the GPU computes, as soon as they are known or guessed, and the next layer's experts while a prompt is read (`prefetch-token`, `prefetch-prompt`).
- **Cache-aware routing:** experts already on the GPU are preferred, off by default because the answers change (`cache-routing=N%`). With `auto:N%` the trial chooses how much, up to your limit.
- **KV indexed paging (like [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) but generic):** the index stays on the GPU and only the KV entries that a token picks are loaded from RAM, so far for the Mistral 5 Nano and Qwen4 model types (`kv-paging`, `kv-pool`).
- **KV entries on the SSD** for chats longer than the RAM holds (`kv-ram`, `kv-dir`).
- **One RAM limit** for the experts and the KV cache together (`ram-max`).
- **Hardware discovery:** sizes are picked at the start from the GPU, its link, the RAM and the model, with fallbacks and warnings.
- **A short trial** after loading keeps the fastest choices (`tune`, `lookup`).
- **CPU help on slow links:** the CPU computes the missing experts, and all those of short prompts, instead of copying them (`cpu-share`).
- **A second GPU with a slow link** keeps experts that the first one often misses, and computes them there (`second-gpu`).
- **Drafts that pay off:** with a draft head, each step checks only as many guessed tokens as are worth their time (`draft-depth`), copies text that the chat repeats (`draft-copy`), and guesses with less work (`draft-vocab`, `draft-pass`).
- **Experts locked in RAM**, so the system can't swap or move them while the GPU reads them (`ram-lock`).
- **Small GPUs:** experts are copied one tensor at a time, so 8 GB cards fit.
- **Kernels tuned for RDNA4:** decode, prompts and fused steps (`gemv`, `gemm`, `fuse`).

## Build the image

You need Linux, Docker Compose, an AMD GPU, and about 35 GB of disk space, mostly for the ROCm base image.

```bash
git clone https://github.com/imagilux/reveries.git
cd reveries
docker compose build
```

This downloads llama.cpp b13449, adds our sources from `engine/`, applies `llama.cpp.patch`, and compiles it for ROCm.

By default, the image is made for the RX 9070 XT, the card that we test with, and also with an RX 6600 as a second one. For another card, set its architecture. For two cards, name both:

```bash
GPU_TARGETS=gfx1100 docker compose build
GPU_TARGETS="gfx1201;gfx1032" docker compose build
```

## Run a model

```bash
MODEL_DIR=/path/to/models MODEL=model.gguf docker compose up -d
```

The chat page is at http://localhost:8080. The engine uses your first GPU. For another one, add `GPU=1`, and for two `GPU=0,1`.

Some models have a draft head in a second file. It guesses the next token, which makes writing faster:

```bash
MODEL_DIR=/path/to/models MODEL=model.gguf DRAFT=draft-head.gguf docker compose up -d
```

## Choose the engine

- `--io-engine reveries` is our engine, and what `compose.yml` uses.
- `--io-engine genesis` is llama.cpp as it is, and the default without the option.

All options are in the help:

```bash
docker compose run --rm reveries --help
```

## Run the tests

They need the GPU for some minutes. Stop the engine first:

```bash
docker compose run --rm --build test
```

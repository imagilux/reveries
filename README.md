# Following the white rabbit

**reveries** is an I/O engine for [llama.cpp](https://github.com/ggml-org/llama.cpp). It runs mixture-of-experts models that are several times larger than your GPU's memory.

- The experts stay in RAM, or partly on the SSD. The GPU caches the ones used most.
- Missing experts are copied ahead, while the GPU is still computing.
- The KV cache can stay in RAM too, if the model has sparse attention with an index, and partly on the SSD for chats that are longer than the RAM holds.
- At the start, the engine checks your GPU, RAM and model, and picks sizes that fit.

Example: Mistral 5 Nano (53 GB) on an RX 9070 XT (16 GB) writes 55 tokens per second, or 64 with its draft head. It has room for up to 262,144 tokens, depending on your free RAM. Plain llama.cpp with default settings writes 30 and has room for 4,096.

## Build the image

You need Linux, Docker Compose, an AMD GPU, and about 35 GB of disk space, mostly for the ROCm base image.

```bash
git clone https://github.com/imagilux/reveries.git
cd reveries
docker compose build
```

This downloads llama.cpp b13449, adds our sources from `engine/`, applies `llama.cpp.patch`, and compiles it for ROCm.

By default, the image is made for the RX 9070 XT, the only card tested so far. For another one, set its architecture:

```bash
GPU_TARGETS=gfx1100 docker compose build
```

## Run a model

```bash
MODEL_DIR=/path/to/models MODEL=model.gguf docker compose up -d
```

The chat page is at http://localhost:8080. The engine uses your first GPU. For another one, add `GPU=1`.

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

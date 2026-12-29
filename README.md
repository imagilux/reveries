# Following the white rabbit

**reveries** is an I/O engine for [llama.cpp](https://github.com/ggml-org/llama.cpp). It runs mixture-of-experts models that are several times larger than your GPU's memory.

- The experts stay in RAM, or partly on the SSD. The GPU caches the ones used most.
- Missing experts are copied ahead, while the GPU is still computing.
- The KV cache can stay in RAM too, if the model has sparse attention with an index, and partly on the SSD for chats that are longer than the RAM holds. For other models, `hkv` keeps it in RAM and a smaller copy on the GPU.
- At the start, the engine checks your GPU, RAM and model, and picks sizes that fit.

Example: Mistral 5 Nano (53 GB) on an RX 9070 XT (16 GB) writes 74 tokens per second, 79 with its draft head, and 93 with a [FITQ file](#make-the-weights-smaller) as well. It has room for up to 262,144 tokens, depending on your free RAM. Plain llama.cpp writes 29 with default settings and room for 4,096 tokens, or 40 when tuned. The [numbers](#speed-and-accuracy) are below.

## Feature set

- **Weight streaming:** the experts stay in RAM or partly on the SSD, and the GPU caches the ones used most (`expert-ram`, `expert-heat`).
- **Predictive expert prefetching:** missing experts are copied while the GPU computes, as soon as they are known or guessed, and the next layer's experts while a prompt is read (`prefetch-token`, `prefetch-prompt`).
- **Cache-aware routing:** experts already on the GPU are preferred, off by default because the answers change (`cache-routing=N%`). With `auto:N%` the trial chooses how much, up to your limit.
- **KV indexed paging (like [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) but generic):** the index stays on the GPU and only the KV entries that a token picks are loaded from RAM (`kv-paging`, `kv-pool`). It works for 10 of the 13 model types with such an index: tested with Mistral 5 Nano and Qwen4, and with tiny test models for DeepSeek V3.2, GLM 5, Kimi K3.1, Hy4, Mistral Large 4 and dots3.note.
- **KV entries on the SSD** for chats longer than the RAM holds (`kv-ram`, `kv-dir`).
- **Head-wise KV cache:** in models with full attention, each head keeps only what it needs of a chat: its keys and values in 8, 5 or 4 bits, or only its last tokens on the GPU and the older ones in RAM (`kv-heads=FILE`, `kv-heads-score`). The engine measures the need of each head while it reads a long prompt, FILE keeps the result. It's off by default, because the answers change a little.
- **KV cache in RAM for models without an index (after [HorizonKV](https://github.com/ashhart/HKV) by Ash Hart):** the whole KV cache is in RAM with 8 bits, and the GPU has a copy with 5 bits for keys and 4 for values. While writing, each attention head searches in the copy and reads the tokens that matter most again from RAM (`hkv`, `hkv-recall`). Prompts are read with all 8 bits. Inkling 2 Mini keeps the answers of an 8-bit KV cache, with 41% less GPU memory for it, and writes 9% faster after 119,000 tokens. It needs an RDNA4 GPU and is off by default, because the answers change a little.
- **One RAM limit** for the experts and the KV cache together (`ram-max`).
- **Hardware discovery:** sizes are picked at the start from the GPU, its link, the RAM and the model, with fallbacks and warnings.
- **A short trial** after loading keeps the fastest choices (`tune`, `lookup`).
- **CPU help on slow links:** the CPU computes the missing experts, and all those of short prompts, instead of copying them (`cpu-share`).
- **A second GPU with a slow link** keeps experts that the first one often misses, and computes them there (`second-gpu`).
- **Drafts that pay off:** with a draft head, each step checks only as many guessed tokens as are worth their time (`draft-depth`), copies text that the chat repeats (`draft-copy`), and guesses with less work (`draft-vocab`, `draft-pass`).
- **Experts and buffers locked in RAM**, so the system can't swap or move them. Each move of memory that the GPU uses would stop it for a moment (`ram-lock`).
- **Small GPUs:** experts are copied one tensor at a time, so 8 GB cards fit.
- **Large models on small GPUs:** the weights that every token needs can get 8, 6 or 5 bits while the model loads (`fixed-weights`). It's off by default, because the answers change a little.
- **Half-bit steps for weights ([FITQ](https://github.com/Morrowmake/fitq)):** `llama-fitq` measures which weights a model is sensitive to and gives each matrix 0.5 to 6 bits. It writes a small second file, the model stays as it is. `fixed-weights=FILE` loads both. It's off by default, because the answers change a little.
- **Kernels tuned for RDNA4:** decode, prompts, fused steps, and attention over a KV cache in 16, 8, 5 or 4 bits (`gemv`, `gemm`, `fuse`). The attention adds up in 32 bits (in prompts only if query heads share keys, as in most new models). llama.cpp uses 16 on these GPUs, which loses many small weights in long chats. `gemm` also computes long prompts with BF16 and F16 weights. With BF16, AMD's matrix library [gives wrong numbers at times](https://github.com/ROCm/rocm-libraries/issues/18474) on these GPUs.
- **Recorded launches on RDNA4:** the GPU gets the kernels of a whole graph as one buffer of commands, instead of one by one, and copies experts without going through HIP (`replay`, needs PCIe atomics and Resizable BAR).
- **A short list of candidates:** words that top-k or min-p would drop anyway never reach the sampler, so the next pass starts earlier (`short-list`).
- **Vulkan, too:** weight streaming with copies ahead also works in a Vulkan build (`-DGGML_VULKAN=ON`). There, Mistral 5 Nano writes 38 tokens per second instead of 26 with plain llama.cpp. While writing, copies ahead need a model like this one, which selects its experts before the attention. KV paging and the tuned kernels need ROCm.

## Speed and accuracy

Mistral 5 Nano on an RX 9070 XT (16 GB) with a Ryzen 7 7700X and 60 GB of RAM. Tokens per second, median of 3 fresh starts (slowest to fastest):

| Setup | Writing, short chat | Writing, 64k chat | Writing, 200k chat |
| --- | --- | --- | --- |
| llama.cpp, default settings | 29.0 (28.3 to 30.0) | no room | no room |
| llama.cpp, tuned | 40.3 (38.7 to 41.2) | 38.4 (37.9 to 38.8) | 33.5 (33.0 to 34.0) |
| reveries | 74.5 (74.0 to 74.7) | 71.3 (71.0 to 71.7) | 68.9 (68.5 to 69.3) |
| reveries, FITQ | 91.2 (90.5 to 91.5) | 86.0 (85.2 to 86.8) | 82.2 (81.2 to 83.1) |
| llama.cpp, tuned, draft head | 36.3 (33.6 to 38.3) | 35.1 (33.7 to 36.6) | 31.7 (30.6 to 32.3) |
| reveries, draft head | 79.1 (77.5 to 80.8) | 80.9 (78.2 to 83.8) | 79.7 (78.9 to 80.2) |
| reveries, FITQ, draft head | 92.9 (89.9 to 97.1) | 91.5 (88.1 to 97.7) | 91.3 (90.9 to 92.0) |

Our card gets very hot under a continuous load, so each answer started below 55 °C, after the text was read (`--cool 55`). The 200k number of the tuned llama.cpp is from one start: our temperature guard ended the two others while they read. Five starts on 26 December gave 33.4 (32.9 to 34.0).

Reading, measured on 26 December without rests, 5 starts:

| Setup | Reading, 64k | Reading, 200k | Seconds to the first word, 200k |
| --- | --- | --- | --- |
| llama.cpp, tuned | 1180 (1180 to 1185) | 808 (808 to 811) | 173.7 (173.0 to 173.7) |
| reveries | 2662 (2661 to 2666) | 2376 (2374 to 2379) | 59.2 (59.1 to 59.2) |
| llama.cpp, tuned, draft head | 932 (931 to 934) | 660 (659 to 661) | 209.4 (209.2 to 209.6) |
| reveries, draft head | 2364 (2363 to 2364) | 2091 (2090 to 2092) | 67.2 (67.2 to 67.3) |

The 200k chat begins with the 64k one, so its numbers are for 140,000 new tokens.

Accuracy against llama.cpp with its default settings (prompts / writing), and memory:

| Setup | KL divergence | Same best word | Context | GPU memory | RAM | Drafts kept | Longest pause | Stopped by the driver |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp, default settings | the reference |  | 4,096 | 14.9 GiB | 1 GiB + 49 GiB file cache | - | 0.05 s | 0.1 s |
| llama.cpp, tuned | 0.0000 / 0.0011 | 100.0% / 99.2% | 210,176 | 15.5 GiB | 4 GiB + 49 GiB file cache | - | 0.05 s | 0.2 s |
| reveries | 0.0017 / 0.0020 | 99.1% / 99.0% | 262,144 | 15.3 GiB | 49 GiB | - | 0.02 s | 0.0 s |
| reveries, FITQ | 0.0036 / 0.0037 | 98.4% / 98.4% | 262,144 | 15.4 GiB | 49 GiB | - | 0.02 s | 0.0 s |
| llama.cpp, tuned, draft head | 0.0000 / 0.0011 | 100.0% / 99.2% | 210,176 | 15.7 GiB | 3 GiB + 49 GiB file cache | 71% | 0.23 s | 0.5 s |
| reveries, draft head | 0.0017 / 0.0020 | 99.1% / 99.0% | 262,144 | 15.4 GiB | 50 GiB | 66% | 0.09 s | 0.0 s |
| reveries, FITQ, draft head | 0.0036 / 0.0037 | 98.4% / 98.4% | 262,144 | 15.5 GiB | 50 GiB | 63% | 0.08 s | 0.0 s |

- **Model file:** [`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) from ggml-org, unmodified: revision `f3fb9c7`, 53,382,640,032 bytes, SHA-256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`. Its experts are MXFP4, the other weights Q8_0. The draft head is the MTP file of the same repository.
- **Tuned llama.cpp:** `--ctx-size 210000 --moe-cache-fit --ubatch-size 4096 --batch-size 4096`, the best of 13 settings that we tried with room for the longest chat. With the draft head: `--ctx-size 210000 --moe-cache-fit --spec-draft-n-max 1`.
- **FITQ:** a second file with the weights that every token needs, 5 bits on average instead of 8, made with `llama-fitq` from our own texts.
- **Accuracy:** measured with 2,048 tokens at a time as in prompts, and with 2 as in writing. If llama.cpp reads 2 instead of 2,048 tokens at a time, it differs from itself by 0.0017, with 98.9% same best words.
- **Longest pause:** between two pieces of one answer. The GPU driver stops all work for a moment when Linux moves memory that the GPU uses. `ram-lock` prevents that if `vm.compact_unevictable_allowed` is 0, as on our PC. With 1, the default on most systems, the engine warns you at the start.

Repeat it on your PC. All single results of ours are in [`bench/results/`](bench/results/):

```bash
python3 bench/bench.py /path/to/models model.gguf --draft draft-head.gguf
```

## Build the image

You need Linux, Docker Compose, an AMD GPU, and about 35 GB of disk space, mostly for the ROCm base image. With an RDNA4 GPU, Resizable BAR must be on in the BIOS setup. If it's off, the engine tells you so and stops.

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

## Make the weights smaller

`llama-fitq` runs once per model and needs the GPU for up to two hours (Mistral 5 Nano on an RX 9070 XT). Give it texts like the ones that you use the model for, one per file, about 80,000 tokens in all. It pauses when the GPU gets too hot, and an interrupted run goes on when you start it again:

```bash
mkdir -p fitq   # put the texts here
MODEL_DIR=/path/to/models docker compose run --rm -v "$PWD/fitq:/fitq" --entrypoint /app/llama-fitq reveries \
    -m /models/model.gguf --in-file /fitq/a.txt,/fitq/b.txt -o /fitq/fixed.gguf --fitq-work /fitq/work
```

Move `fixed.gguf` to your models and start with both files:

```bash
MODEL_DIR=/path/to/models MODEL=model.gguf ENGINE=reveries,fixed-weights=/models/fixed.gguf docker compose up -d
```

Afterwards you can delete `fitq/work`. It takes several GB and belongs to root, like all files from the container.

For Mistral 5 Nano, a file with 5 bits on average takes 1.7 GiB less GPU memory and writes 20% faster. The most likely next word is the same as with 16-bit weights in 97.8% of 47,387 places. With the 8 bits of the original file, it is 98.5%.

The number format is [FITQ 2.0](https://github.com/Morrowmake/fitq) by Morrowmake, written again for this engine. Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0, see [`LICENSE-fitq`](engine/licenses/LICENSE-fitq).

## Choose the engine

- `--io-engine reveries` is our engine, and what `compose.yml` uses.
- `--io-engine genesis` is llama.cpp as it is, and the default without the option.
- `ENGINE=genesis` or `ENGINE=reveries,name=value,...` before `docker compose up` sets it, with options.

All options are in the help:

```bash
docker compose run --rm reveries --help
```

## Run the tests

They need the GPU for some minutes. Stop the engine first:

```bash
docker compose run --rm --build test
```

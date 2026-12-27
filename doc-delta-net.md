# Nano's delta net on the RX 9060 XT: a patch to test

For the agent that works on reveries on the PC. Written on the Mac on 2026-12-26. It replaces steps 2, 3 and 5 of section 5.2 in `REVERIES-9060XT-GUIDE.md`.

**What you get:** a finished patch for reveries that makes Nano's delta net do about a third of today's work. It is tested on a Mac GPU, and compiled and emulated for your card. **It has never run on an AMD GPU.** Your job is to find out whether it is correct and faster there.

How sure each statement is:

| Mark | Meaning |
|---|---|
| [Mac] | measured on an M5 Pro |
| [offline] | compiled for gfx1200 with clang 22, or run in a CPU emulator of the real kernel source |
| [calc] | calculated |
| [open] | only the card can tell |

## What the patch changes

Nano updates its state three times per token. The state has 128 rows and 64 columns. Today llama.cpp pads it to 128 columns and treats each update as a token of its own.

| Change | Effect | Same bits as before? |
|---|---|---|
| **Native**: 64 columns instead of 128 | half the work, half the state memory | yes [Mac]. On AMD I expect the same, and `gdn-check` tests it [open] |
| **Skip**: decay only in the first update, output only after the third | 334 instead of 462 instructions per token and wave [offline] | yes on the Mac. On AMD the rounding may differ slightly |
| **Joined**: the three updates in one pass | 265 instructions, and 1 wait for a sum across the wave instead of 6 [offline] | no, rounding differs |

Native is always on. One environment variable chooses the rest:

| Setting | Kernel |
|---|---|
| `GGML_GDN_N_STEP=0` | native only, with today's three separate updates |
| `GGML_GDN_JOINED=0` | native + skip |
| neither | native + joined (the default) |

**Apply it as a whole.** Without the line for ROCm in `ggml-backend.cpp`, the delta net silently runs on the CPU.

**Saved chats:** state files from before the patch don't load any more, because the state is half as big.

## What to expect

| | Expectation |
|---|---|
| Reading | **7–10% faster at 61K tokens** [calc]. Never more than about 15%, because the delta rule was about 13% of the reading time |
| Writing | at most 1–2% [calc]. A pass for one token is mostly other work |
| GPU memory | about 25 MB less per chat slot [calc], room for about 7 more experts |

The 13% was read off a chart of an older reveries on a 9070 XT. Measure the share on your card before you judge the result.

**The Mac's speedup is not a forecast.** There, a layer went from 3,324 to 855 µs for 512 tokens [Mac]. But most of the gain beyond the padding came from handling four columns per SIMD group, and the AMD kernel already does that.

## Steps

Do them in this order. Stop at the first one that fails.

### 1. Build both versions from the same commit

The patch was made for reveries `dc70820` (llama.cpp b13449). In the folder of reveries:

```bash
D=/path/to/reveries-9060xt-delta-net

GPU_TARGETS=gfx1200 docker compose build
docker tag reveries:b13449 reveries:before

cp "$D/delta-net.patch" . && cp -r "$D/card" .
git apply "$D/dockerfile.patch"
GPU_TARGETS=gfx1200 docker compose build
docker tag reveries:b13449 reveries:delta-net
```

From then on, `docker compose up` starts the patched version. To go back: `docker tag reveries:before reveries:b13449`.

**If the patch doesn't apply**, the code has moved on or already has its own delta net changes. `commits/` has the same change in ten parts. Three spots need care:

- **`llama-memory-recurrent.cpp`:** the rows for pending values must be `ssm_d_inner` wide, not padded.
- **Replay counts:** reveries already counts three steps per token (`inp->n_step`). Don't multiply twice.
- **Output scale:** it must come from the key width (128), not from the value width.

**If the kernel doesn't compile:** AMD's own compiler has never seen this code. Take out `commits/10` (joined) with `patch -R -p1`, then `commits/09` (skip), and find the part that fails. Native needs `07` and `08`.

The Dockerfile change has not been built, because the Mac has no ROCm.

### 2. Is it correct?

```bash
GPU_TARGETS=gfx1200 docker compose run --rm --build test sh card/run-card-tests.sh
```

This runs all three kernels through llama.cpp's operator tests, a new bit comparison (`gdn-check`) and reveries' Nano tests with rejected drafts. On the Mac everything passes, with 130 of 130 bit comparisons identical.

**Look at `gdn-check` first.** It checks that replaying accepted drafts gives exactly the same state as running the tokens directly. The other tests can't see small errors there: a replay loop that I broke by 2 parts in 10 million passed all of them, and only `gdn-check` failed.

| Result | What to do |
|---|---|
| All pass | go on |
| `128x64 is not supported` | the delta net would run on the CPU. Check `ggml-backend.cpp` and `supports_op` in `ggml-cuda.cu` |
| Replay differs with `GGML_GDN_N_STEP=0` too | today's kernel has the same problem. Note it and go on, but tell the user |
| Replay differs only with skip or joined | fix this first. **Prime suspect:** the replay loop computes the decay with a scalar `exp`, the main loop with a vector `exp` [offline]. Make both the same |
| "Native vs padded" differs | not expected. Find the cause before you go on |

Then run reveries' own tests: `docker compose run --rm test`.

**Last, check the real model.** The tests above also pass if the delta net falls back to the CPU:

```bash
card/where.sh /path/to/models model.gguf
```

It must print only `ROCm0`, and `ok`.

### 3. Is the kernel faster?

```bash
docker compose run --rm test sh card/gdn-bench.sh
```

**Nano before the patch** is the row "padded", column "today". **After it**, the row "native", column "skip" or "joined". For comparison, the Mac [Mac], in µs per layer:

| State | Tokens | Today | Skip | Joined |
|---|---|---:|---:|---:|
| native | 1 | 6.00 | 4.28 | 4.14 |
| native | 512 | 1,699 | 864 | 855 |
| native | 2,048 | 7,440 | 3,535 | 3,429 |
| native | 2 replayed + 2 | 14.2 | 8.4 | 8.6 |
| padded | 1 | 9.81 | 6.14 | 6.16 |
| padded | 512 | 3,324 | 1,693 | 1,560 |
| padded | 2,048 | 19,501 | 6,981 | 6,305 |
| padded | 2 replayed + 2 | 25.7 | 13.8 | 14.1 |

**Skip or joined?** On the Mac they are equal at Nano's shape. On your card I expect joined to win when reading, because each wave waits for one sum instead of four. That is a guess [open].

**Rule:** use joined only if it is at least 5% faster than skip at 512 and at 2,048 tokens. Otherwise use skip. It has simpler code and needs fewer registers.

**If native is hardly faster than padded,** the card isn't full: one chat gives only about 6 waves per SIMD unit [calc]. Then the length of the chain of waits counts, not the number of columns, and joined should matter more.

### 4. Is the quality the same?

```bash
card/quality.sh /path/to/models model.gguf text.txt /path/to/work
```

Use text that Nano didn't write, at least 65,000 tokens. The work folder needs about 1 GB per chunk, so 16 GB [calc].

**The rule is already in the script:** a version passes if the whole 95% interval of its loss is below 0.005 nats per token. If a version is "UNCLEAR", run once more with `CHUNKS=48`. If it is still unclear, count it as failed: go back from joined to skip, or from skip to native. Don't keep adding text until it passes.

- **16 chunks score about 33,000 tokens.** That is less than the 360,000 we used on the Mac, but more than the 7,000 that gave a false alarm. If the interval for "noise" already reaches 0.005, use more chunks before you look at the other rows.
- **Don't compare with zero.** The tool stores rounded scores and shows a loss of about 0.0015 even for bit-identical results [Mac]. The script compares with a second run of the old build instead.
- **Don't use a fixed KL limit.** With Dory 2.0, joined changed the predictions by a KL divergence of only 0.000001, also after 32,000 tokens [Mac]. But Dory has no experts. In Nano, a tiny change can select another expert, and llama.cpp already differs from itself by 0.0017 (from the reveries README, 9070 XT).

### 5. Is Nano faster?

```bash
printf 'FROM reveries:delta-net\nENV GGML_GDN_JOINED=0\n' | docker build -t reveries:delta-net-skip -
card/speed.py /path/to/models model.gguf --draft draft-head.gguf reveries:before reveries:delta-net-skip reveries:delta-net
```

The versions take turns, three fresh starts each. **Don't call `bench/bench.py` twice on one day by hand:** it names the result after the date and commit, so the second run overwrites the first.

**Keep the patch if** reading at 64K is at least 3% faster and writing is not slower. If the speed is the same, it is still worth keeping for the memory, as long as steps 2 and 4 pass.

**If writing gets slower,** first check whether the kernel still writes the state and the draft inputs straight into the cache. llama.cpp does that by matching a pattern (`ggml_cuda_try_gdn_cache_fusion` in `fusion.cu`). I read that code in reveries' version, and 128×64 fits the pattern, but it hasn't run [open]. A build with `-DGGML_CUDA_DEBUG` as a compiler flag prints "fused gated_delta_net" for each match.

## If there is time left

In order of what I'd try:

1. **Joined with two columns per wave in the replay loop.** With replay, joined needs 114 registers, so only 12 instead of 16 waves fit per SIMD unit. Two columns need 70, but 107 instead of 66 instructions per column [offline]. With 6 waves per unit it shouldn't matter. Try it only if joined is slower than skip in the row "2 replayed + 2".
2. **Move normalization and gates into the kernel** (step 4 of section 5.2). llama.cpp's `prologue` kernel does this for other models, but only for 128×128.
3. **The copies around the convolution** (step 6 of section 5.2). They took about as long as the delta rule itself.
4. **`v_permlanex16` instead of `ds_swizzle`** for the last step of the sums, six per token in joined.

**Not worth trying:** the matrix-core kernel. llama.cpp never chooses it on your chip, before or after the patch.

## What the Mac work taught us

- **Layout beat algebra.** With one column per SIMD group, joining the updates gave almost nothing (1,708 instead of 1,825 µs). Four columns nearly halved the time with either method. So measure the layout before you improve the formula.
- **The best kernel depends on the shape.** For Dory (96 heads, 64×32), joined took 20% less time than skip at 512 tokens. For Nano (24 heads, 128×64) they are equal.
- **Passing tests can hide a fallback.** `test-backend-ops` counts an unsupported operation as passed. `run-card-tests.sh` checks for that.
- **The whole model stayed bit-identical** with native and skip, compared with unpatched reveries on two small random Nano models, on the CPU, on the GPU and with the expert cache [Mac]. Joined differed by less than the CPU differs from the GPU.
- **Other models are not affected:** all 625 of reveries' model tests pass with both engines, before and after the patch [Mac].

## Not checked

- Anything on an AMD GPU: speed, correct results, the `exp` in the replay loop.
- The build with AMD's own compiler. It may use registers differently than clang 22.
- The real Nano model with this patch, also on the Mac.
- Two GPUs, and Vulkan. With Vulkan, the delta net now runs on the CPU, so **don't use this patch for a Vulkan build**.

## Files

| Path | Content |
|---|---|
| `delta-net.patch` | the whole change, applied after reveries' own patch |
| `dockerfile.patch` | applies it in the Docker build and adds the tests |
| `card/` | the scripts and the test program for steps 2 to 5 |
| `commits/` | the same change in ten parts |
| `results/mac-kernel.md` | all Mac timings and layouts |
| `results/amd-offline.md` | registers, instructions, emulator results |
| `results/dory-kl/` | the quality runs with Dory |
| `offline-tools/` | the emulator and the compile script, only to read. They need files that exist only on the Mac |

**If a raw result and this guide disagree, the guide is right.** The raw files were written before the change was combined with reveries. To count registers on the PC, add `-Rpass-analysis=kernel-resource-usage` to the HIP compiler flags.

**Upstream:** nothing has been posted anywhere. The part for non-square states is from the open llama.cpp pull request #32765. llama.cpp wants AI use disclosed in pull requests. Ask the user before you open one.

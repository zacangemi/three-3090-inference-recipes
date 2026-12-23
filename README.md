# Tuning Qwen and DeepSeek on Three RTX 3090s

[![Repository validation](https://github.com/zacangemi/three-3090-inference-recipes/actions/workflows/validate.yml/badge.svg)](https://github.com/zacangemi/three-3090-inference-recipes/actions/workflows/validate.yml)

I wanted a coding model to keep answering quickly after it had read a large project. My workstation has three 24 GiB RTX 3090s, 128 GB of system RAM and one 16-core Threadripper PRO 9955WX. I used llama.cpp to measure the time spent reading new input (**prefill**) and the time spent writing the next answer (**decode**). Everything here is single-stream.

**Qwen:** A third GPU raised raw generation from **42.61 to 52.62 tokens/s** early in a frozen conversation. At 261,873 input tokens the gain was **19.49 to 20.99**. A separate, placement-matched DFlash2 experiment delivered **1.82–1.92×** pooled decode throughput and shortened the complete replay by **17.7–18.7%**.

**DeepSeek:** The same cold **261,872-token** input took **25:23** on the original recipe, **13:42** after optimizing prefill, and **13:12** on the final recipe. The latter recovered generation speed as well. On four archived tool turns, the estimated time saved by the final change at equal output lengths was **5.1 seconds**. How the application uses the engine matters.

[Read the published blog post](https://blog.zacharycangemi.com/2026/12/11/what-im-aiing-with-3-rtx-3090s/) · [Methods and launch instructions](METHODS.md) · [Six recorded configurations](recipes) · [Underlying measurements](data)

## Qwen · what a third card and a drafter each bought

I used **Qwen3.8-Flash-Next UD-Q4_K_XL** with the 95.4 GiB BF16 lookup table. The default download ships a smaller table. [Which table to download](METHODS.md#workstation-and-recipes) In the hardware comparison the two-card arm used one Founders Edition and an INNO3D at 350 W each. The three-card arm used the INNO and both FEs at 250 W each, with roughly 21.1 GiB more target weights in VRAM. Card count, placement and power changed together. The measured gain applies to these configurations. [Hardware evidence](https://github.com/zacangemi/local-llm-infrastructure-v3/blob/main/docs/third-rtx-3090.md#what-the-capacity-bought-in-llamacpp)

### What did a 250 W cap cost in decode?

I set a 250 W board-power limit on each 3090 to keep the workstation within my electrical budget. Three cards at 250 W have a combined GPU allowance of **750 W**, down from **1,050 W** at 350 W each. The runs recorded GPU board power. Whole-system draw at the outlet was unmeasured.

I replayed the same 26 Qwen requests once at each cap, keeping all three cards and the weight placement fixed. **Speculative decoding was disabled in all four runs** (`--spec-type none`). The DFlash2 test below was a separate experiment at 250 W. The table reports generation in tokens/s. The early column averages three probes at 4,382–5,281 input tokens. The boundary column is one probe at 261,873 tokens. The pooled column covers all 25 fixed-length generation probes.

| Cap per GPU | Early decode | Boundary decode | Pooled decode | Pooled change vs 350 W |
|---:|---:|---:|---:|---:|
| 250 W | 52.62 | 20.99 | 31.371 | −0.04% |
| 275 W | 52.84 | 21.05 | 31.390 | +0.02% |
| 300 W | 52.89 | 21.04 | 31.364 | −0.07% |
| 350 W | 53.06 | 21.02 | 31.385 | Reference |

![Decode loss versus 350 W. At 250, 275, 300 and 350 W per GPU the measured losses were 0.04%, −0.02%, 0.07% and 0%.](figures/qwen-power-decode.png)

At 350 W per card, median draw during generation was **201 W on the INNO, 192 W on the upper Founders Edition and 163 W on the lower FE**. With one replay per cap, the tiny reversals in decode give little reason to prefer 275 or 300 W for speed.

![Fresh prefill loss versus 350 W. At 250, 275, 300 and 350 W per GPU the losses were 4.35%, 1.88%, 0.90% and 0%.](figures/qwen-power-prefill.png)

On the same 25 probes, reading 247,904 fresh tokens pooled **592.6 t/s at 250 W and 619.6 at 350 W**, a **4.35% loss** at the lower cap. Single-stream decode often spends much of each step moving weights and cached state. Prefill processes many input tokens together, giving the GPU more arithmetic to do per byte read. The measured power response fits that explanation. Pinpointing the limiting operation on this CPU/GPU split would require a kernel profile. I kept 250 W for daily use. The DFlash2 and DeepSeek results here were measured at that setting. [NVIDIA’s inference guide](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) · [Per-request engine timings](data/qwen-requests.csv) · [Cap readbacks and decode power](data/qwen-power-caps.csv) · [Decode at all nine input depths](https://github.com/zacangemi/local-llm-infrastructure-v3/blob/main/data/third-3090-power-sweep.csv)

### What did DFlash2 buy at 250 W?

For the **drafter** comparison I held all three cards at 250 W and gave the raw control the same target-weight placement as DFlash2, including CPU expert weights in block 11. DFlash2 proposes tokens which the target model checks together. Its benefit depends on how many proposals survive verification.

![Qwen decode against input depth and elapsed minutes for a placement-matched raw control and two depth-five DFlash2 runs.](figures/qwen-decode.png)

### Choosing a Qwen draft depth

Draft depth is the maximum number of tokens the drafter can propose in one round. The target can accept fewer. I used the Q4_0 DFlash2 drafter and kept its probability cutoff at 0.75. In the November sweep, only the maximum depth changed between 5, 6 and 7. Each decode rate pools the 25 fixed-output probes. Acceptance and elapsed time cover all 26 requests, including the vision check. [November launch settings](recipes/qwen-november-d5.json) · [DFlash2 model card](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF)

| Three-card trial | Pooled decode | Draft tokens accepted | Entire replay, including load | Strict vision check |
|---|---:|---:|---:|---|
| Raw control | 31.1 t/s | — | 13:07 | Pass |
| DFlash2 depth 5, first run | 59.8 t/s | 6,773 / 7,691 (88.1%) | 10:40 | Pass |
| DFlash2 depth 5, repeat | 56.7 t/s | 6,598 / 7,586 (87.0%) | 10:48 | Pass |
| DFlash2 depth 6 | 57.9 t/s | 6,726 / 7,951 (84.6%) | 10:46 | Pass |
| DFlash2 depth 7 | 59.5 t/s | 6,832 / 8,239 (82.9%) | 10:42 | Failed requested structure |

Depth seven got the most proposals accepted. Its entire replay still finished between the two depth-five times. At the boundary the two depth-five runs generated at **40.24 and 28.24 t/s** on the same request. Near 166K they both exceeded 64 t/s. The repeated-list probes favored speculation, and the sampler was unseeded. Depth seven named the correct shapes in order but returned objects where the caller requested strings. Depth five passed twice, so I kept it. The later production-build study adds depths 1–4 and repeats the full comparison. The December production recipe uses a newer engine and moves two additional expert tensors to host RAM. A sweep on that recipe needs its own depth-five control. [November requests](data/qwen-requests.csv) · [Replay times and checks](data/qwen-trials.csv) · [December recipe](recipes/qwen-original.json)

### All seven depths on Qwen Original

With drafting off I measured **31.1 tokens/s** across the fixed-output probes. The two depth-five passes delivered **60.7 and 61.9 tokens/s**. The highest pooled decode rate in the sweep was **66.5 tokens/s** at depth 7. The shortest complete 26-request replay took **10m 29s** at depth 7. The study includes a separate cold full-window read and an archived tool request for every setting. [Complete December comparison, charts and timings](QWEN-DRAFT-DEPTH.md)

## DeepSeek · two changes for two different bottlenecks

I kept **DeepSeek-V4.1-Flash-1017 UD-IQ1_M**, the BF16 vision projector, Q8_0 K/V caches and the Q8_0 DSpark drafter at depth three across the three December recipes. The five target shards total approximately 233.2 GiB, including the SSD-backed lookup table. The 72 GiB on the GPUs is distributed across three devices. Expert weights also reside in system RAM.

| Recipe | Target batch / microbatch | Layer split | Cold prefill | Cold read time | Decode after cold read | Pooled decode on growing history |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,024 / 512 | 10/10/21 | 171.9 t/s | 25:23 | 30.8 t/s | 32.2 t/s |
| Prefill optimized | 2,048 / 2,048 | 10/9/22 | 318.6 t/s | 13:42 | 30.7 t/s | 29.8 t/s |
| Performance Lab | 2,304 / 2,304 | 10/10/21 | 330.6 t/s | 13:12 | 32.5 t/s | 34.6 t/s |

**The first change made room to read.** At fixed placement and logical batch 1,024, raising the physical microbatch from 512 to 1,024 cut a cold 131,302-token read from **698 to 474 seconds**. For the 2,048 recipe I moved the routed expert down-projection tensors in two additional blocks (15 and 22) to host RAM and rebalanced the layers. The three GPUs held **2.44 GiB fewer target weights** and reserved **4.47 GiB more target compute buffers** in total. A larger batch needs space to work. [Isolated microbatch test](data/deepseek-microbatch.csv) · [Placement records](data/deepseek-placement.csv)

**The second change made more of generation run efficiently.** I redistributed the target layers, changed which expert projections stayed in host memory, and added a **1,536 MiB** cache shared across the GPUs for frequently used routed experts. After it fills, the CPU-share setting is **0.95** for misses. Hits can use the GPU. The five growing requests pooled **317.0 → 327.6 t/s prefill** and **29.8 → 34.6 t/s decode** between Prefill optimized and Performance Lab. These changes were qualified together. [Runtime cache behavior](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/docs/moe-cache.md) · [Full timing extract](data/deepseek-window.csv)

![Fresh prefill and decode rates for the three DeepSeek recipes over five growing inputs from 8,192 to 261,872 tokens.](figures/deepseek-window.png)

**Why qualification changed my choice.** A promising 2,560-microbatch candidate crossed the experiment’s 512 MiB per-card headroom floor near 248K, reaching 499 MiB. A 2,432 candidate stayed above the floor but omitted the requested shape descriptions on the cold 261,627-token image test. The selected 2,304 recipe answered correctly and reached sampled minima of **825 / 1,039 / 815 MiB** in CUDA device order. Those are three observed outcomes. A single image response cannot establish how batch size affects general model quality. [Qualification records](data/deepseek-qualification.csv)

### Why I kept DeepSeek’s DSpark at depth three

Unsloth extracted the three-stage DSpark block drafter from DeepSeek’s checkpoint and recommends the Q8_0 file. Its llama.cpp recipe uses `--spec-type draft-dspark --spec-draft-n-max 3`. The block was trained for up to five token positions. Three was fastest in Unsloth’s tests. [Unsloth’s drafter guide](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark/README.md#notes)

In November I replayed the same three archived requests at each setting. Their input lengths were 10,352, 18,723 and 30,579 tokens. Elapsed time sums the three client requests, including prefill and decode, after the server was ready.

| DSpark setting | Pooled decode | Three requests elapsed |
|---|---:|---:|
| Off | 26.53 t/s | 212.16 s |
| Depth 2 | 29.57 t/s | 209.10 s |
| Depth 3 | 29.07 t/s | 209.05 s |
| Depth 3, repeat | 28.64 t/s | 209.86 s |
| Depth 5 | 25.20 t/s | 212.99 s |

Depth two decoded fastest in this sample. It finished within **0.05 seconds** of the first depth-three pass and within the variation between the two depth-three runs. Depth five took longer. I kept three and spent the full-window tests on the costliest part of the job, reading a long prompt cold. Depths one and four and a full-window comparison across draft depths remain open. [Per-request measurements](data/deepseek-draft-depth.csv) · [Timing method](METHODS.md#how-the-numbers-were-derived)

## What happened over hours of real work

I also grouped every completed native request from two earlier project runs by hour. Qwen completed 431 requests over about 5h 51m. Its hourly pooled decode stayed between **48.35 and 52.83 t/s**. DeepSeek Original completed 374 requests over about 9h 49m, with hourly pooled decode from **23.66 to 29.45 t/s**. Neither session showed a steady hourly decline. This helps explain why the controlled context curve and the speed a user experiences over an afternoon can look different. Both ran on llama.cpp build 3156, before the December tuning comparison. The sessions followed different paths through the work. [Per-request engine measurements](data/production-sessions.csv)

![Pooled generation rate by hour. Qwen spans six hourly bins around 50 tokens per second. DeepSeek spans ten bins between roughly 24 and 29 tokens per second.](figures/production-decode.png)

## What I would run

- **Qwen Original** for fast iteration. The December production control read a cold 261,872-token input at 554.8 t/s and generated at 73.5 t/s on a highly predictable 128-token continuation. All 105 draft proposals were accepted. An archived 49,493-token tool request accepted 224 of 290 proposals and generated at 64.4 t/s. Workload and acceptance belong beside the headline rate. [December timings](data/qwen-december.csv)
- **DeepSeek Performance Lab** for a long, single-user session on this machine. In a separate cache-only experiment, 1.75 GiB improved pooled growing decode to 36.4 t/s, yet the four-turn equal-output estimate was 171.3 seconds versus 170.7 at 1.50 GiB. The 2.00 GiB cache left 0.47 decimal GB free on the slot-1 card at its lowest sample. I kept 1.50 GiB. [Cache trials](data/deepseek-cache-trials.csv)
- **For another workstation**, begin with a cold read, a cached extension, a fixed-output decode and a real tool or vision turn. Repeat at the longest context you intend to use. Record fresh tokens, accepted drafts, wall time and the lowest free memory on each card.

## Reproduce the analysis or inspect a recipe

```sh
python3 analyze.py
python3 serve.py deepseek-performance --print
```

The first command checks 566 request timings against paired entries from 34 native server logs and recomputes the headline rates. It needs only Python 3 and the included CSVs. [Native timing lines](data/native-timings.csv) The second prints the launch arguments without loading a model. [Methods, units, model files and launch instructions](METHODS.md) · [Six recorded configurations](recipes) · [Underlying measurements](data)

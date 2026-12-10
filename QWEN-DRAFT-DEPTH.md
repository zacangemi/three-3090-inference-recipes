# Qwen Original across seven DFlash2 draft depths

How far ahead should a drafter guess when a single user fills a 262,144-token context? I used the December Qwen Original recipe on three 24 GiB RTX 3090s at 250 W each. I kept the same model placement, 512-token microbatch, Q8_0 K/V caches, Q4_0 drafter and 0.75 probability cutoff. I ran the control first, then depths 5, 1, 7, 3, 6, 2, 4 and 5. Each pass started a fresh llama.cpp server on build 3377 (1579b0254). [Tested settings](recipes/qwen-original.json)

With drafting off I measured **31.1 tokens/s** across the fixed-output probes. The two depth-five passes delivered **60.7 and 61.9 tokens/s**. The highest pooled decode rate in the sweep was **66.5 tokens/s** at depth 7. The shortest complete 26-request replay took **10m 29s** at depth 7.

**I kept depth 5 as the production default.** Depth 7 saved **10–14 seconds** versus the two depth-five passes on a roughly eleven-minute replay. Seven is the candidate I would test next on sustained code generation. To change the unattended agent default, I would want a repeatable advantage across independent coding and tool requests at long context.

## Prefill, decode and the clock

| Draft depth | Fresh prefill | Decode | Decode at 261,873 | Cold prefill | Full replay | Drafts accepted | Vision |
|---|---:|---:|---:|---:|---:|---:|---|
| Drafter off | 561.0 | 31.1 | 21.1 | 559.2 | 13m 16s | — | Pass |
| 1 | 556.9 | 46.9 | 29.5 | 553.9 | 11m 30s | 94.5% | Pass |
| 2 | 556.7 | 55.1 | 35.7 | 553.7 | 10m 58s | 91.8% | Pass |
| 3 | 556.8 | 57.5 | 31.0 | 553.7 | 10m 51s | 89.0% | Pass |
| 4 | 556.9 | 59.2 | 32.7 | 553.7 | 10m 47s | 88.0% | Fail |
| 5, first pass | 557.3 | 60.7 | 45.1 | 554.1 | 10m 43s | 86.1% | Pass |
| 5, repeat | 557.0 | 61.9 | 40.0 | 554.0 | 10m 39s | 87.2% | Pass |
| 6 | 554.8 | 63.3 | 29.9 | 553.8 | 10m 38s | 85.6% | Pass |
| 7 | 556.8 | 66.5 | 32.9 | 553.9 | 10m 29s | 85.6% | Pass |

Rates are tokens/s. Fresh prefill and pooled decode use the same 25 fixed-output probes. Each pass processed 247,904 fresh input tokens in those probes and timed 9,446 decode intervals. Full replay time starts before model load and ends after the boundary response. It includes the vision request. Acceptance counts all 26 requests.

The structured vision check passed in **8 of 9** passes. At depth four the target identified the three shapes in the right order, but encoded each as a JSON object with separate color and shape keys. The caller required a list of strings. A single response at this setting documents a concrete integration failure and leaves its frequency open.

![Decode across context for each draft depth, with separate early and late depth-five passes.](figures/qwen-original-depth-decode.png)

Around 166K input tokens, depth 7 delivered **78.6 t/s** and the two passes at depth 5 delivered **67.7 and 72.7 t/s**. At the 261,873-token boundary those readings were **32.9** at seven and **45.1 and 40.0** at five. That last point is one response per pass. The two measurements at five show how much the sampled continuation can change the result on identical input.

Each point pools native decode time within that input band. Eight bands contain three 384-token probes. The rightmost point uses a single 255-token output, leaving 16 positions free. A long input can reuse nearly all its prefix. The per-band file gives the fresh tokens, actual input lengths and both phase durations. [Per-band data](data/qwen-original-depth-bands.csv)

The separate cold input forced all 261,872 tokens through prefill in every arm. Cold rates spanned **553.7–559.2 tokens/s**. The growing-conversation column measures only the newly processed input in a mixture of longer extensions and short cached turns. [Request-level fresh and cached token counts](data/qwen-original-depth-requests.csv)

![Pooled growing-context prefill and fully cold prefill for all nine passes.](figures/qwen-original-depth-prefill.png)

## One real tool request and per-card memory

After the primary sequence each server handled the cold code-text prompt and then the same archived 49K-token tool request. These timings are separate from the 26-request replay. The archived request used greedy sampling, seed 23 and a 1,024-token cap. A pass means the output selected an offered function and produced a JSON object for its arguments. The harness never executed the call. Actual output lengths appear beside the time.

| Draft depth | Tool output tokens | Tool decode t/s | Tool request time | Tool call format | Min free MiB (CUDA0 / 1 / 2) |
|---|---:|---:|---:|---|---|
| Drafter off | 261 | 41.4 | 96.3 s | Pass | 2067 / 2401 / 1391 |
| 1 | 276 | 52.7 | 93.6 s | Pass | 1559 / 1503 / 1305 |
| 2 | 254 | 56.0 | 95.1 s | Pass | 1557 / 1491 / 1305 |
| 3 | 267 | 55.0 | 93.2 s | Pass | 1555 / 1489 / 1301 |
| 4 | 264 | 62.6 | 92.7 s | Pass | 1553 / 1489 / 1301 |
| 5, first pass | 338 | 65.2 | 93.4 s | Pass | 1553 / 1487 / 1299 |
| 5, repeat | 338 | 57.1 | 94.3 s | Pass | 1553 / 1487 / 1299 |
| 6 | 222 | 65.0 | 92.0 s | Pass | 1553 / 1487 / 1299 |
| 7 | 314 | 62.9 | 93.3 s | Pass | 1553 / 1485 / 1297 |

The off control spent **89.0 s** reading the archived input. Depth 5 (first pass) spent **87.3 s** on the same read. Total time moved from **96.3 to 93.4 s**, with 261 and 338 output tokens respectively. An agent turn that spends most of its time reading can gain very little wall time from a faster decoder.

Minimum free VRAM is sampled during inference at roughly one-second intervals, in CUDA device order (slot 4 FE, slot 7 FE, slot 1 INNO3D). The run CSV includes the sample counts, peak core temperatures and the median combined board draw sampled during the main sequence. [Run and hardware data](data/qwen-original-depth-runs.csv)

## How the comparison was checked

The first attempt stopped before the first token. Build 3377 rejects a tool grammar combined with a ban on end-of-generation tokens. For the 25 fixed-length text probes, I passed the original messages and tool definitions through the running server’s chat template, then gave the rendered prompt to its plain completion endpoint. The model still saw the tools and history in its input. The real tool request and the late vision check used the chat endpoint with its normal grammar. The vision check compared the parsed JSON with the expected record, including the ordered list of shapes.

The fixed probes ask for long numbered lists. Primary sampling used the original unseeded requests. Each depth except five had one pass, and the long boundary has one response per pass. The two controls at five show repeat variation. This suite measures inference on these inputs and gives one observation of tool formatting per arm. The public CSVs contain request hashes and timings. Private prompts and generated text stay local. [Methods](METHODS.md) · [Native log excerpts](data/native-timings.csv)

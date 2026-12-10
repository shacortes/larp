# larp on Intel Arc Pro B70 (Linux): performance investigation

**The goal** was more than 30 fps real at native 2560×1440 with ray tracing on. "Real" means no upscaling and no frame generation.

**The outcome:** native 1440p stays at about **21 fps** (≈47 ms a frame). The GPU is the limit, and nothing we found moves it past about 22. Over 30 real fps is reached only at a lower native resolution: 936p gives 31.4 fps. The owner chose to stay at 1440p, so this document records what was measured and why.

The other conclusions in brief:
- The cost is the title's own GPU workload (about 840 compute programs a frame, plus RT), together with the maturity of Intel's shader compiler. larp's translation overhead and its queueing are not the cost: everything we removed or reorganised there came out at noise level or slower.
- About half the frame is a resolution-independent floor of small passes that run one after another, so neither upscaling nor lower resolution scales well.
- A current NVIDIA card on Windows lands in the same place: an RTX 5070 reports 22–27 fps on the Series X profile in [larpcity/larp#3158](https://github.com/larpcity/larp/issues/3158), and changing resolution or DLSS barely helps there either.
- The ray-tracing GPU hang under Mesa's jay compiler was root-caused and reproduced headlessly; see "The jay ray-query hang" below. The fix belongs upstream: Mesa's policy forbids AI-written code in jay.

Branch `arc-b70-notes` is the build in daily use: upstream larp `main` (db1f46b) plus the commits listed below. All numbers come from a headless gamescope harness: the same save, a scripted walk, 4 screenshots per run, and the fps read from larp's own frame log. Runs repeat within about ±1 fps. Run-to-run image noise between identical configs, as mean absolute pixel difference from motion and timing, is 7–36.

## Setup

| | |
|---|---|
| GPU | Intel Arc Pro B70 (Battlemage BMG-G31, 32 Xe2 cores, 32 GB), `xe` kernel driver, GuC firmware |
| CPU / RAM | Ryzen 9 9900X (12C/24T) / 64 GB (60 GB usable) |
| OS | Arch Linux, kernel 7.2 |
| Stack | larp (this branch) → Proton Experimental / vkd3d-proton 3.2 → Mesa ANV, **Mesa main 18c6ec2fa3d** + [`docs/arc-b70/mesa-main-18c6ec2fa3d.diff`](docs/arc-b70/mesa-main-18c6ec2fa3d.diff) |
| Shader compilers | **jay** for everything except shaders with ray queries, which go to **brw** (see "The jay ray-query hang") |
| larp env (measurements) | `LARP_UPSCALER=xess LARP_UPSCALER_SCALE=native` (XeSS as anti-aliasing only, so true native), `LARP_FRAME_GENERATION=off`, `LARP_FP16_FULL=1`, `VKD3D_CONFIG=pipeline_library_app_cache` (DXR on) |
| Daily play config | XeSS quality + FSR frame generation 2x: about 28 real fps, about 55 shown |

## Commits on top of upstream main

- `fix(linux)`: adds `linux/mesa/intel-ray-query-shaders-use-brw.patch`. **Without it, enabling RT hangs the GPU:** the rcs engine resets with "Timedout job" about 50–70 s into the world. The cause is now known (see below).
- `fix(gpu)`: an exposure-histogram wait on Intel.
- `feat(gpu)`: **XeSS SR upscaler** (`LARP_UPSCALER=xess`, `LARP_UPSCALER_SCALE=native|quality|…|0.42`). This is how we get true native with TAA.
- `feat(capture)`: `LARP_CAPTURE_FULL`.
- `feat(gpu)` ×2: `LARP_CARD_TIMES` summaries. They print the card's time by class (dispatch / mesh draw / vertex draw / layer / gaps) and the dispatches bucketed by length.
- larp PR #3600 (5 commits): native FP16 lowering, `LARP_FP16_FULL=1`.

## Where the time goes (native 1440p, RT on)

From GPU timestamps (`LARP_CARD_TIMES`). Timestamps inflate the total to about 70 ms against about 47 ms uninstrumented, so read the shares, not the absolute values.

| Class | Share | Notes |
|---|---|---|
| Compute dispatches | **~70%** | ~1,770 a frame over ~840 distinct programs, mostly one dispatch each |
| ↳ repeats of the same program | ~3 ms | batching repeats can't help |
| ↳ ~1,430 dispatches < 20 µs | ~6 ms | ~4 µs each, launch-bound |
| Mesh + vertex draws | ~15–20% | 6,000–9,500 draws a frame |
| larp's own passes ("layer") | ~7% | copies and conversions |
| Gaps between lists | ~4% | |

**Heaviest compute programs** (instrumented, from the top-programs report on branch `claude-shaders`):

| Program | ms a frame | What it is |
|---|---|---|
| `6d7fe7745ab9c6d8` | 4.4 (3 dispatches) | larp's RT V-buffer replacement (ray-query visibility), brw, SIMD32 |
| `f22a76fcb967ee59` | 2.6 | larp's second RT replacement, brw, SIMD32 |
| next ~12 | 0.5–1.2 each | lighting, post-processing |
| long tail | < 0.4 each | hundreds of programs |

Apart from the RT pair there is no hotspot. Running the whole RT stack costs only about 4 fps (RT off gives 21 → 25, but interiors go black, so it is not an option).

## Resolution scaling: a fixed floor

The current build, true native, RT on, frame generation off. The size is set with `LARP_RESOLUTION`.

| Native resolution | Real fps | Frame time |
|---|---|---|
| 2560×1440 | 21.2 | 47 ms |
| 1920×1080 | 27.8 | 36 ms |
| **1664×936** | **31.4** | 32 ms |
| 1280×720 | 36.9 | 27 ms |

A linear fit gives about **20 ms that do not depend on resolution** plus about 7 ms per million pixels. The fixed part is hundreds of short passes that run one after another, each too short to saturate memory bandwidth. That is why upscaling helps so little: XeSS quality gives about 27–28 fps, performance about 30–32, and ultra performance about 34–36.

## Hardware state while running

The render engine is about 99% busy. Clock is 2.8 GHz (RP0, the maximum) at 181 W of the 230 W cap, 64 °C, and the throttle reasons read **none**. The title submits **0 ms** of work to its own compute queue.

## Everything tried (native 1440p, RT on, frame generation off)

| Change | Result | Kept? |
|---|---|---|
| Mesa 10-25 pin → Mesa main 18c6ec2fa3d | 18.5 → 19.2 fps (+4%) | ✅ |
| larp release line → upstream main (shader optimiser passes etc.) | 19.0 → 20.4 (+7%) | ✅ |
| larp PR #3600 native FP16 (`LARP_FP16_FULL=1`) | 20.4 → 21.2 (+4%) | ✅ |
| HPLOC BVH builder (Mesa) | ±0 at native | (it's in main anyway) |
| brw instead of jay for **all compute** shaders | **−25%** (15 fps) | ❌ |
| Mesa MR !43682 Large GRF (`anv_allow_large_grf=true`) | not measured: brw-only, and brw is −25% | ❌ |
| jay for ray-query shaders | GPU hang (rcs reset): root-caused below | ❌ |
| Barrier-removal test | slightly slower; barriers aren't the cost | ❌ |
| RT off (`nodxr`) | 25 fps (+4) | ❌ (interiors go black) |
| All game quality settings to low | +1 fps; the picture barely changes | ❌ |
| Fewer draws (draw-distance settings) | +0.5–1.5 | ❌ |
| `INTEL_SIMD_DEBUG=cs16` / `cs32` (forced compute SIMD width) | 19.9 / 21.0 | ❌ |
| vkd3d-proton 3.2 `no_descriptor_heap` | 20.8 | ❌ |
| vkd3d-proton 3.2 `no_default_heap_robustness` | 20.7 | ❌ |
| `INTEL_DEBUG=no-jay` globally | infeasible: 88k pipelines, 46 GB RAM, compile stalls | ❌ |
| FSR instead of XeSS as the native anti-aliaser | 21.1 against 21.2 | (no difference) |
| **Async compute: compute split onto CCS** (`LARP_COMPUTE_SPLIT`, see below) | 14–20 fps, always slower | ❌ |
| **Host float fast paths on Intel** (`LARP_HOST_FLOAT_INTEL=1`): `=4` exact med3 | 21.3 against 21.2 | ❌ (noise) |
| same, `=7` all bits (not bit-exact) | 21.7 against 21.2 | ❌ (+0.5, inexact) |
| **Mesa's driconf defaults for vkd3d** (the custom ICD never loaded them: built with `DATADIR=/usr/local/share`, which is missing). Via `DRIRC_CONFIGDIR`, fresh caches: the 3 perf options (`anv_state_cache_perf_fix`, `anv_promote_cbv_to_push_buffers`, `anv_enable_push_pointer_promotion`) | 21.2 against 20.8 | ❌ (noise) |
| same, Mesa's full stock `00-anv-defaults.conf` | 20.9 against 20.8 | ❌ (noise) |
| **Merge neighbouring buffer loads** (`LARP_MERGE_LOADS=1`, bit-exact) | 21.1 against 20.8; the first run crashed once at load | ❌ (noise) |

## Async compute (issue #1, idea 1): measured dead

The B70's compute engine (CCS) sits idle, so the idea was to move the title's compute work there and overlap it with the draws. The work was done with Vibe (Mistral) in PR #2 (instrumentation) and PR #3 (the split), plus an independent second implementation on branch `claude-split`.

**What the instrumentation showed (PR #2):**
- Nearly every long compute run holds at least one of the title's barriers that names a graphics stage. Most are `PIXEL_SHADING`/`ALL_SHADING` sync bits, then generic-read layouts; render-target and depth layouts are a minority.
- Runs that hold no such barrier, and so could move as they stand: about **1.7 ms a frame**.
- Cutting the runs at those barriers leaves about 9 stretches of more than 20 dispatches a frame, holding about 15 ms instrumented. On paper that was enough to try.

**What the split did:**

| Run (branch `claude-split`) | Pieces / dispatches moved per frame | Avg fps |
|---|---|---|
| split off | — | **21.6** |
| split, pieces kept on the **graphics** queue (`LARP_COMPUTE_SPLIT_QUEUE=graphics`) | 13.7 / ~1,290 | 19.7 |
| split → CCS, waits at the piece's end | same | 18.2 |
| split → CCS, waits at the consumer (`LARP_COMPUTE_SPLIT_WAIT=consumer`) | same | 17.1 |
| split → CCS, consumer, `LARP_COMPUTE_SPLIT_N=5` | more | 14.3 |

**Why it loses:**
- The cutting alone costs about 1.9 fps. About 5 submissions a frame become 150–180 segments, and each one is a full submit.
- Moving the pieces to CCS then adds two cross-engine handoffs per piece on the frame's dependency chain, and they cost more than any concurrency recovers.
- The pictures were correct in every mode.

Bugs fixed on the way, in both implementations:
- a `OnceLock` re-entrancy deadlock at device creation;
- texture copy-backs recorded on a compute-type list (`E_INVALIDARG` when `N=5`);
- breakers that ended stretches where they shouldn't (`sync_wait`, `sync_cache`, ExecuteIndirect, value writes);
- several consumer-ordering gaps (`SYNC_ALL_SHADING` not counted as compute, and the piece's ending barrier never checked as its consumer).

## Per-shader side: no big inefficiency in the translation

A static analysis of all 8,031 cached compute DXIL shaders found:
- ~13% of instructions are buffer loads plus their address math. 75% of raw loads read one dword, each with its own clamp (`UMin 0x7FFFFFC0`).
- 49% of compute shaders declare `[WaveSize(32)]`, which forces jay to SIMD32.
- 76% use float max/min with a -0/+0 ordering fixup, at about 11 per 1,000 instructions.

Removing these costs came to almost nothing on the GPU:
- **Host float fast paths on Intel:** +0.1 for the exact variant, +0.5 for everything (not exact).
- **Bit-exact load merging** (branch `fable-loads`): only merges loads it can prove identical. That is 9% fewer raw loads and 1.5% fewer instructions, giving +0.3 fps, which is noise.

The translation is not where the frame goes.

## The jay ray-query hang: root cause, reproduced

**Symptom:** with ray-query shaders compiled by jay, the rcs engine resets ("Timedout job") after about a minute in the world. Our Mesa patch sends ray-query shaders to brw instead, which is stable.

**Cause** (static analysis, then confirmed on hardware):
- jay emits the sync trace-ray message at SIMD16 and splits SIMD32 shaders into two halves (`jay_simd_width.c`).
- The clone for the second half keeps the **same destination**, and `jay_to_binary.c` applies no split offset to a SEND destination. So **both halves write the same status register**.
- Lanes 16–31 then read a register no message is known to write, and lanes 0–15 can read the other half's status.
- Bit 0 of that status is "proceed further". A stale 1 keeps `while (rayQueryProceed())` looping forever, which hangs the GPU.

**Reproducer:** [`docs/arc-b70/jay-rq-repro/`](docs/arc-b70/jay-rq-repro/). It is headless Vulkan, has no window, takes 30 seconds, and its loop is bounded so it does not hang.

| Config | Result (1.47 billion rays) |
|---|---|
| brw, subgroup 32 | PASS, 0 errors |
| jay, subgroup 16 | PASS, 0 errors |
| jay, subgroup 32 | **FAIL**, 826 million errors |

Per-lane errors under jay SIMD32: about 5.7 M each in lanes 0–15 and about 45.9 M each (nearly every ray) in lanes 16–31.

**Status:**
- Mesa's `AGENTS.md` and jay's README forbid AI-written changes in `src/intel/compiler/jay`.
- So the fix (give each split SEND its own GRF of the status vector) is written up for upstream in [`docs/arc-b70/jay-rq-repro/UPSTREAM-ISSUE.md`](docs/arc-b70/jay-rq-repro/UPSTREAM-ISSUE.md) and has not been implemented here.
- [`docs/arc-b70/mesa-intel-jay-ray-query-override.diff`](docs/arc-b70/mesa-intel-jay-ray-query-override.diff) adds `INTEL_JAY_RAY_QUERY=1`, which sends ray-query shaders back to jay despite the brw patch. It is outside jay and is needed for testing.

**Expected gain:** small. The whole RT stack costs about 4 fps and jay is about 25% faster than brw, so roughly +1 fps.

**Rejected workaround:** moving the replacement shaders to `WaveSize(16)`, which jay handles correctly. All 59 of them rely on 32-lane wave operations (ballots, lane reads).

## Measurement pitfalls (cost us runs)

- **gamescope's `-W/-H` does not change the render size.** Use `LARP_RESOLUTION` with one of its presets. An unsupported size such as `1600x900` silently falls back to 4K.
- **`LARP_UPSCALER=fsr` without `LARP_FSR_PATH`** silently falls back to the title's own upscaler at a non-native scale, giving a false ~30 fps "native". Check `max_render=` in the log.
- **The pipeline cache is keyed on the vkd3d blob header, not on `INTEL_*` env.** To test `INTEL_*` flags, use a separate `LARP_CACHE_DIR` plus `MESA_SHADER_CACHE_DISABLE=true`.
- **A Mesa built with the default prefix looks for driconf in `/usr/local/share/drirc.d`.** If that is missing, the per-app defaults are silently off. Here it made no measurable difference, but set `DRIRC_CONFIGDIR` or build with `--prefix=/usr` to match a normal install.
- **`LARP_CARD_TIMES` slows the run** (21 → about 15 fps). Read its shares, not its fps.

## Branches in this fork

| Branch | What |
|---|---|
| `arc-b70-notes` | daily build plus this document |
| `vibe/card-times-compute-runs-30276c` (PR #2) | compute-run / barrier / cut instrumentation |
| `vibe/compute-split-30276c` (PR #3) | the compute split, as Vibe wrote it |
| `claude-split` | the split with the deadlock, copy-back, breaker and consumer fixes, plus `LARP_COMPUTE_SPLIT_QUEUE=graphics` |
| `claude-shaders` | heaviest-compute-programs report, `LARP_HOST_FLOAT_INTEL` |
| `fable-loads` | bit-exact `LARP_MERGE_LOADS` with tests |

None of the experiment branches should be merged: none of them improves performance. They are kept for the record.

## What could still help

- **The jay ray-query fix upstream** (about +1 fps), which would also let the RT shaders benefit from jay's future work.
- **Mesa/jay maturity in general:** jay is new, and each Mesa bump so far gave a few percent.
- **A faster GPU or a lower native resolution.** 936p native already gives 31 real fps.

# GTA VI via larp on Intel Arc Pro B70 (Linux): performance investigation

The goal is **more than 30 fps real at native 2560×1440 with ray tracing on.** "Real" means no upscaling and no frame generation. The current result is **about 21 fps** (≈47 ms a frame), and the GPU is the limit.

This branch (`arc-b70-notes`) is the build in daily use: upstream larp `main` (db1f46b) plus a handful of commits. Everything below was measured on it or on its predecessors. All numbers come from a headless gamescope harness: the same save, a scripted walk, 4 screenshots per run, and the fps read from larp's own frame log. Runs repeat within about ±1 fps.

## Setup

| | |
|---|---|
| GPU | Intel Arc Pro B70 (Battlemage BMG-G31, 32 Xe2 cores, 32 GB), `xe` kernel driver, GuC firmware |
| CPU / RAM | Ryzen 9 9900X (12C/24T) / 64 GB (60 GB usable) |
| OS | Arch Linux, kernel 7.2 |
| Stack | larp (this branch) → Proton Experimental / vkd3d-proton → Mesa ANV, **Mesa main 18c6ec2fa3d** + the patch in [`docs/arc-b70/mesa-main-18c6ec2fa3d.diff`](docs/arc-b70/mesa-main-18c6ec2fa3d.diff) |
| Shader compilers | **jay** for everything except shaders with ray queries, which go to **brw** (see the hang below) |
| larp env | `LARP_UPSCALER=xess LARP_UPSCALER_SCALE=native` (XeSS as anti-aliasing only, so it is true native), `LARP_FRAME_GENERATION=off`, `LARP_FP16_FULL=1`, `VKD3D_CONFIG=pipeline_library_app_cache` (DXR on) |

## Commits on top of upstream main

- `fix(linux)`: adds `linux/mesa/intel-ray-query-shaders-use-brw.patch`. **Without it, enabling RT hangs the GPU.** The rcs engine resets with "Timedout job" about 50–70 s into the world: jay miscompiles SIMD32 ray-query compute shaders. Still true on Mesa main 18c6ec2fa3d, which was re-tested today. The upstream partial fix "jay: partially fix simd32 ray query" (5233651bf09) is not enough.
- `fix(gpu)`: an exposure-histogram wait on Intel.
- `feat(gpu)`: **XeSS SR upscaler** (`LARP_UPSCALER=xess`, `LARP_UPSCALER_SCALE=native|quality|…|0.42`). This is how we get true native with TAA.
- `feat(capture)`: `LARP_CAPTURE_FULL`.
- `feat(gpu)` ×2: `LARP_CARD_TIMES` summaries. It prints the card's time by class (dispatch / mesh draw / vertex draw / layer / gaps) and the dispatches bucketed by length.
- larp PR #3600 (5 commits): native FP16 lowering, `LARP_FP16_FULL=1`.

## Where the time goes (native 1440p, RT on)

From GPU timestamps (`LARP_CARD_TIMES`). Timestamps inflate the total to about 70 ms against about 50 ms uninstrumented, so read the shares, not the absolute values.

| Class | Share | Notes |
|---|---|---|
| Compute dispatches | **~70%** | ~1,850 a frame |
| ↳ ~200 dispatches > 50 µs | most of the compute | the real work: lighting, post, RT |
| ↳ ~1,430 dispatches < 20 µs | ~6 ms | tiny passes, not dominant |
| Mesh + vertex draws | ~15–20% | 6,000–9,500 draws a frame |
| larp's own passes ("layer") | ~7% | copies and conversions |
| Gaps between lists | ~4% | |

The top compute shaders are:
- larp's ray-query replacement shader, 3.0 ms, compiled by brw and pixel-bound.
- An RT V-buffer pass, 2.7 ms.
- Then a long, flat tail: about 12 shaders at 0.7–1.5 ms each, and many at 0.25 ms with 4 dispatches each.

There is no single hotspot.

**Resolution scaling is weak, and most of the frame is a fixed floor:**

| Native resolution (RT on) | Real fps |
|---|---|
| 1280×720 | ~30–33 |
| 1920×1080 | ~25–26 |
| 2560×1440 | ~21 |

So roughly 30 ms of the frame does not depend on resolution.

## Hardware state while running

The render engine is about 99% busy. Clock is 2.8 GHz (RP0, the maximum) at 181 W of the 230 W cap, 64 °C, and the throttle reasons read **none**. The title submits **0 ms** of work to its compute queue, so there is nothing for async compute to overlap.

## Tried (native 1440p, RT on, frame generation off)

| Change | Result | Kept? |
|---|---|---|
| Mesa 10-25 pin → Mesa main 18c6ec2fa3d | 18.5 → 19.2 fps (+4%) | ✅ |
| larp release line → upstream main (shader optimiser passes etc.) | 19.0 → 20.4 (+7%) | ✅ |
| larp PR #3600 native FP16 (`LARP_FP16_FULL=1`) | 20.4 → 21.2 (+4%) | ✅ |
| HPLOC BVH builder (Mesa) | ±0 at native | (it's in main anyway) |
| brw instead of jay for **all compute** shaders | **−25%** (15 fps) | ❌ |
| Mesa MR !43682 Large GRF (`anv_allow_large_grf=true`) | not measured: brw-only, and brw is −25% | ❌ |
| jay for ray-query shaders | GPU hang (rcs reset) | ❌ |
| `VKD3D_CONFIG=…,no-resource-barrier`-style barrier test | slightly slower; barriers aren't the cost | ❌ |
| RT off (`nodxr`) | 21–24 fps (only +4) | ❌ (interiors go black) |
| All game quality settings to low | +1 fps; the picture barely changes | ❌ |
| Fewer draws (draw-distance settings) | +0.5–1.5 | ❌ |
| `INTEL_SIMD_DEBUG=cs16` / `cs32` (forced compute SIMD width, fresh caches) | 19.9 / 21.0, no gain | ❌ |
| vkd3d-proton 3.2 `no_descriptor_heap` (old descriptor-buffer path) | 20.8, no gain | ❌ |
| vkd3d-proton 3.2 `no_default_heap_robustness` | 20.7, no gain | ❌ |
| `INTEL_DEBUG=no-jay` globally | infeasible: 88k pipelines, 46 GB RAM, compile stalls | ❌ |

For reference, with upscaling (frame generation off): XeSS quality gives about 27–28 fps, performance about 30–32, and ultra performance about 34–36. The fixed floor caps upscaling as well.

## Open question

What else could cut a **resolution-independent ~30 ms of mostly compute work** on Xe2 under vkd3d-proton and ANV? Ideas we have not tried:

- forcing the subgroup size or SIMD width per shader
- ANV or vkd3d descriptor-heap and root-signature overhead
- typical inefficiencies when translating AMD GCN ISA to DXIL that jay handles badly
- push constants versus root constants
- tuning ANV's L3 or SLM partitioning

Concrete env vars, Mesa options or code-level suggestions are welcome.

# Task for a coding agent: cut larp's fixed GPU cost on Intel Arc (Xe2)

> **Status (2026-12-10): concluded.** Idea 1 (async compute) was implemented (PR #2, PR #3, branch `claude-split`) and measured slower in every mode. The per-shader ideas (float fast paths, load merging) came in at noise level. See `ARC-B70-INVESTIGATION.md` for the full results.

**Read first:** [`ARC-B70-INVESTIGATION.md`](../../ARC-B70-INVESTIGATION.md) at the repo root. It has the setup, the measurements and everything already tried.

## Goal

The title, through larp on an Intel Arc Pro B70 (Xe2, Linux, vkd3d-proton 3.2 → Mesa ANV with the jay compiler) runs at **about 21 fps at native 1440p** with ray tracing on. The target is **more than 30 fps without upscaling or frame generation**. About 30 ms of the 47 ms frame does not depend on resolution. It is mostly compute: about 1,850 dispatches a frame, of which about 200 are heavy. The GPU is 99% busy at maximum clocks. The title puts all its work on the graphics queue.

## What I want from you

**Code changes in larp** (Rust, this repo) that make the *same picture* cheaper on Intel. Deliver them as a **pull request against the `arc-b70-notes` branch**. If you only have analysis, post it as a comment on the linked issue.

Rules:
- **No visual change.** Same image, same settings. No upscaling, frame generation, or lower quality.
- **Opt-in behind an env var** (`LARP_…=1`), so each change can be A/B-tested on its own.
- **Measurable:** say what `LARP_CARD_TIMES=1` output (class totals and the dispatch length histogram, see `crates/larp-gpu/src/cardzones.rs`) should change if the idea works.
- **Builds** for `x86_64-pc-windows-msvc` like the rest of larp (cargo xwin). Don't break other vendors: gate on Intel (`is_intel` / adapter vendor 0x8086) where it matters.
- I can't run anything for you. The owner will build it and measure it headless at native 1440p, and report fps back on the issue.

## Candidate ideas, from most to least promising (pick, refute or add)

1. **Use the second host queue for compute** (`crates/larp-gpu/src/queues.rs`). `COMPUTE_TYPE` is `D3D12_COMMAND_LIST_TYPE_DIRECT`, and the title's compute queue gets nothing anyway. Could larp move barrier-isolated compute stretches of the graphics stream to a real `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, which is the CCS engine on Xe2, and overlap them with draws? Work out the dependency and resource-state constraints that the comment in `queues.rs` lists, and what a minimal, safe first version would look like.
2. **Batch tiny dispatches.** Of about 1,850 dispatches a frame, about 1,430 take under 20 µs (≈6 ms in total). Are there runs of same-pipeline, same-root-arguments dispatches with no barrier between them that larp could merge, or record without re-emitting root state?
3. **Cheaper larp passes.** The layer's own work is about 7% of the frame and the gaps between lists are about 4%. Look for avoidable copies, conversions or list splits on Intel.
4. **Translation quality** (`crates/larp-shader`): patterns from GCN ISA that come out badly on Intel. Examples: 64-bit integer emulation, redundant `Coherent`/`globallycoherent` UAVs, wave-size assumptions, or anything that forces SIMD16 or spills.

## Already ruled out (don't re-propose)

- Game settings
- Ray tracing off
- Barriers (`no-resource-barrier` test)
- brw instead of jay for compute (−25%)
- Large GRF (brw-only)
- Clocks and power
- jay for ray-query shaders (GPU hang, a Mesa bug)
- The vkd3d-proton 3.2 upgrade (already on it)
- `INTEL_SIMD_DEBUG=cs16` / `cs32`, `VKD3D_CONFIG=no_descriptor_heap`, `no_default_heap_robustness`: all measured, no gain

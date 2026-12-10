# jay: SIMD32 ray queries return wrong results (and hang in real workloads); the split sync trace-ray SEND halves share one status destination

**Hardware:** Intel Arc B70 (BMG G31, Xe2), xe KMD.
**Mesa:** main @ 18c6ec2fa3d (it includes 5233651bf09 "jay: partially fix simd32 ray query").

## Summary

Ray-query compute shaders that require subgroup size 32 give wrong `rayQueryProceed` / candidate / committed results under jay. In real workloads (vkd3d-proton titles using DXR 1.1 inline ray queries with `[WaveSize(32)]`), this hangs the render engine: the rcs engine resets with "Timedout job" after about a minute. The likely cause is that `while (rayQueryProceed())` never terminates for some lanes.

The same shaders are correct with brw at SIMD32, and with jay at SIMD16.

## Reproducer

The reproducer is a headless Vulkan compute test: no WSI, about 600 lines of C plus one GLSL shader. The scene is 4 instances of a 4-quad BLAS, so each ray crosses 16 non-opaque layers. Every expected candidate and committed hit is known, and the shader checks its own results per lane. The Proceed loop is bounded, so the test does not hang.

| Config | Result |
|---|---|
| brw, `requiredSubgroupSize = 32` | **PASS**: 1,467,996,575 rays, 0 errors |
| jay, `requiredSubgroupSize = 16` | **PASS**: 0 errors |
| jay, `requiredSubgroupSize = 32` | **FAIL**: 825,748,232 errors |
| jay, SIMD32, two queries (shadow stack) | **FAIL**: same |

**Per-lane errors at SIMD32 under jay:**
- lanes 0–15: about 5.73 M each;
- lanes 16–31: about 45.87 M each (roughly every ray).

The second SIMD16 half is almost always wrong, and the first half is wrong less often.

(Attach `main.c`, `rq.comp`, `build.sh`. The binary also takes `--max-steps 0` for an unbounded loop that reproduces the real hang.)

## Analysis (static reading of the code)

1. `jay_from_nir.c` (around line 2190) allocates the sync trace-ray status as a UGPR vector covering the full dispatch width, which is 2 GRFs at SIMD32. It emits one SEND with `simd_width = 16`, which is then split.
2. `jay_simd_width.c` (around lines 136–172) clones the SEND for the second half. It adjusts the header globals pointer, but the clone keeps **the same destination**.
3. `jay_to_binary.c` (around lines 113–124) applies the split offset to UGPR operands only for uniform instructions, MOV and CVT. A SEND destination gets no offset, so **both halves write the first GRF**.
4. `jay_lower_send.c` (around lines 150–158) derives the response length from the whole vector, so each SIMD16 message claims 2 GRFs. brw claims 1 per half (`brw_lower_simd_width.cpp`, `brw_lower_logical_sends.cpp`) and gives each half its own slice of the destination.
5. The status is then read for all 32 lanes (`jay_from_nir.c` around line 2232). Lanes 0–15 can read the status of lanes 16–31, and lanes 16–31 read a GRF no message is known to write. Bit 0 is "proceed further" (`brw_nir_lower_ray_queries.c`), so a stale 1 keeps `rayQueryProceed()` looping, which is the hang.

The per-lane error pattern above matches this.

**Suggested direction (not a patch):** when the RT sync SEND is split in `jay_simd_width.c`, give each half its own GRF of the status vector, so that the response length works out to 1 GRF per half, as brw does.

A minor, separate difference: jay builds the pre-trace fence descriptor with `route_to_lsc = false` (`jay_from_nir.c` around line 964), while brw passes `true` (`brw_from_nir.cpp` around line 4596).

---
*The analysis and the reproducer were made with LLM assistance (static analysis and review only; no jay code was written), per src/intel/compiler/jay/README.md. The results were measured on real hardware.*

# Measured compute

Observed compute monitoring segment; startup and earlier training were not sampled.

Monitoring began `2026-12-04T00:47:21.053413+00:00` and ended `2026-12-04T01:09:21.113679+00:00`.
Observed duration: **22.0 minutes**; **265 samples**.

**Memory is unified on Spark.** NVIDIA process allocation, process RSS and system memory pressure overlap. They are not additive; device-wide dedicated VRAM usage was unavailable.

| Measurement | Time-weighted average | Maximum |
| --- | ---: | ---: |
| NVIDIA-reported project GPU allocation | 34.22 GiB | 34.22 GiB |
| Project process RSS | 18.92 GiB | 18.98 GiB |
| System total minus available memory | 55.03 GiB | 55.30 GiB |
| NVIDIA GPU utilization | 75.90 % | 96.00 % |
| Project CPU use (100%=one core) | 347.93 % | 392.59 % |
| NVIDIA power reading | 40.64 W | 46.45 W |
| GPU temperature | 61.17 C | 72.00 C |

Integrated NVIDIA power reading over covered samples: **14.90 Wh**. This excludes unsampled time and is not total computer wall energy.

![Observed compute plots](compute_usage.png)

Averages use trapezoidal time integration over valid adjacent samples. Missing readings remain unavailable rather than becoming zero.
The graph uses one-minute bins; the summary retains extrema from the original sampling interval. GPU utilization is the driver reading and does not independently identify the rendering/physics bottleneck.
Per-phase summaries and measurement coverage are in compute_summary.json. This monitored segment cannot reconstruct earlier VRAM or startup averages.

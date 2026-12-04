# Measured compute

Observed compute monitoring segment; startup and earlier training were not sampled.

Monitoring began `2026-12-04T03:08:13.032159+00:00` and ended `2026-12-04T03:08:23.033188+00:00`.
Observed duration: **0.2 minutes**; **3 samples**.

**Memory is unified on Spark.** NVIDIA process allocation, process RSS and system memory pressure overlap. They are not additive; device-wide dedicated VRAM usage was unavailable.

| Measurement | Time-weighted average | Maximum |
| --- | ---: | ---: |
| NVIDIA-reported project GPU allocation | Unavailable | Unavailable |
| Project process RSS | 1.17 GiB | 2.33 GiB |
| System total minus available memory | 4.40 GiB | 5.42 GiB |
| NVIDIA GPU utilization | 0.00 % | 0.00 % |
| Project CPU use (100%=one core) | Unavailable | Unavailable |
| NVIDIA power reading | 9.38 W | 12.82 W |
| GPU temperature | 47.75 C | 48.00 C |

Integrated NVIDIA power reading over covered samples: **0.03 Wh**. This excludes unsampled time and is not total computer wall energy.

![Observed compute plots](compute_usage.png)

Averages use trapezoidal time integration over valid adjacent samples. Missing readings remain unavailable rather than becoming zero.
The graph uses one-minute bins; the summary retains extrema from the original sampling interval. GPU utilization is the driver reading and does not independently identify the rendering/physics bottleneck.
Per-phase summaries and measurement coverage are in compute_summary.json. This monitored segment cannot reconstruct earlier VRAM or startup averages.

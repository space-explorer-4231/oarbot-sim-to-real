# Measured compute

Observed compute monitoring segment; startup and earlier training were not sampled.

Monitoring began `2026-12-04T03:13:43.348563+00:00` and ended `2026-12-04T04:32:03.516197+00:00`.
Observed duration: **78.3 minutes**; **941 samples**.

**Memory is unified on Spark.** NVIDIA process allocation, process RSS and system memory pressure overlap. They are not additive; device-wide dedicated VRAM usage was unavailable.

| Measurement | Time-weighted average | Maximum |
| --- | ---: | ---: |
| GPU utilization | 66.81 % | 96.00 % |
| NVIDIA-reported GPU allocation | 12.19 GiB | 20.49 GiB |
| Project CPU use (100%=one core) | 264.75 % | 772.78 % |

Average project CPU use equals **2.65 busy cores**, or **13.24%** of SVR2's verified 20-core capacity.

![Observed compute plots](compute_usage.png)

Averages use trapezoidal time integration over valid adjacent samples. Missing readings remain unavailable rather than becoming zero.
The graph uses one-minute bins; the summary retains extrema from the original sampling interval. GPU utilization is the driver reading and does not independently identify the rendering/physics bottleneck.
Per-phase summaries and measurement coverage are in compute_summary.json. This monitored segment cannot reconstruct earlier VRAM or startup averages.

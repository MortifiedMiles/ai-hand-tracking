# 7. GPU detection

Date: 2026-12-28

## Status

Accepted. Replaces the CPU delegate chosen in ADR 0002.

## Context

On the CPU, detection used about 26 ms of the 33 ms between camera images.

Both delegates were timed on an Apple M1 with macOS 27.3.1 and MediaPipe 1.5.0,
on 240 drawn 1280x720 images of two moving hands, fed at 30 images per second on
a worker thread. The first 10 images are left out of the latency figures.

| | CPU | GPU |
| --- | --- | --- |
| Detection, median | 25.8 ms | 15.3 ms |
| Detection, p95 | 26.5 ms | 17.6 ms |
| Process CPU use, share of one core | 99% | 73% |
| Images with both hands found | 240 | 240 |

The two placed landmarks a median of 1.2 pixels apart, p95 3.8, with the same
left and right labels. The GPU had one 102 ms outlier in this run; the CPU's
worst was 33 ms.

Shrinking the image first did not help on the CPU. On the GPU it saved a few more
milliseconds when run without pacing, but its effect on real hands was not
measured, so the full image is kept.

## Decision

Create the landmarker on the GPU. If MediaPipe raises an error while creating or
first running it, log a warning and use the CPU.

Run one blank image through the landmarker when it opens, so that first-use setup
happens before the camera starts.

## Consequences

About half of each frame interval is now free on the capture thread.

The fallback handles errors that MediaPipe reports. It cannot handle a crash
inside the native library, which would end the process.

The blank image warms up palm detection only. The first frames that contain a
hand are still slower.

# 2. MediaPipe version

Date: 2026-12-27

## Status

Accepted. ADR 0007 replaces the CPU delegate with the GPU.

## Context

MediaPipe 1.5.0 is classified alpha, and a separate project reported 1.0.1's
Tasks graph aborting during initialization on an M1 host. Whether 1.5.0 worked
on this Mac was the main open risk.

Tested on macOS 27.3.1 (26C91), Python 3.13.3, opencv-contrib-python 4.14.0.94.
1.5.0 loaded, created a hand landmarker on the CPU (XNNPACK) delegate, and
processed 200 webcam frames. No other version was tested here, and the GPU
delegate was not tried. Any failure seen before the macOS update was not
recorded, so this does not establish what fixed it.

Latency over those 200 frames at 1280x720, measured from the image reaching the
process to the result being available: median 26.4 ms, p95 28.9 ms, max 43.8 ms.
That run never had two hands in view.

A second 200-frame run had two hands in 89 frames: median 25.1 ms, p95 26.6 ms,
against 27.0 ms and 27.8 ms for its 111 one-hand frames. Five frames arrived more
than 50 ms after the one before: three at startup and two as a second hand
appeared. The longest interval was 96 ms.

## Decision

Pin mediapipe 1.5.0 and use the CPU delegate.

Run the landmarker in VIDEO mode, not LIVE_STREAM. LIVE_STREAM may drop input
images without reporting it, and its Python dispatcher queues results without a
bound when the callback is slow. VIDEO mode gives one result per image.

## Consequences

Inference runs on the capture thread, so a slow frame callback lowers the frame
rate. The stage 3 bus must accept a frame without blocking.

`seq` has no gaps at the producer's callback by construction. Images the camera
driver discards while inference is running show up only as a longer interval
between `capture_ts_ns` values.

# 5. Camera images travel beside the frame

Date: 2026-12-28

## Status

Accepted

## Context

The preview draws landmarks over the camera image, but `LandmarkFrame` must not
carry pixels: at 1280x720 they are 2.7 MB per frame, and most consumers never
need them. Opening the camera a second time would give the preview a different
image from the one the landmarks came from.

## Decision

`Producer` takes an optional `on_image(seq, image)` callback, called just before
the frame with the same `seq` is published. The preview keeps the last eight
images in an `ImageBuffer` and draws each frame only on its own image.

Rendering is a pure function from a frame and an image to a new image. The
window is separate, and runs on the main thread because macOS requires it, while
capture and detection run on a worker thread.

## Consequences

The frame contract and the bus are unchanged, and consumers that ignore images
pay nothing for them. Dots cannot trail the hand they belong to, but the whole
picture is delayed by capture-to-result latency plus the smoother's two frames.

The buffer holds about 22 MB at 1280x720. Splitting the preview into its own
process would need a separate way to share images.

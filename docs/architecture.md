# Architecture

One producer turns webcam images into landmark frames. Any number of consumers
read those frames, each at its own pace.

```mermaid
flowchart LR
    camera[Built-in webcam] --> producer[Producer<br/>producer.py]
    model[MediaPipe hand landmarker<br/>GPU, or CPU as fallback] <--> producer
    producer -- LandmarkFrame --> bus[FrameBus<br/>bus.py]
    producer -- "seq and image" --> images[ImageBuffer<br/>renderer.py]
    bus -- LatestFrame queue --> smoother[LandmarkSmoother<br/>smoothing.py]
    smoother --> renderer[render<br/>renderer.py]
    images --> renderer
    renderer --> window[PreviewWindow<br/>preview.py]
    bus -. RingBuffer queue .-> asl[Sign recognition<br/>not built]
    bus -. LatestState queue .-> control[Gesture control<br/>not built]
```

Dashed lines are planned consumers. Their queue types exist and are tested; the
consumers do not exist yet.

## Modules

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `frame.py` | The contract: `LandmarkFrame` and `HandObservation` | numpy |
| `transform.py` | Normalized coordinates to pixels, and mirroring | `frame` |
| `producer.py` | Camera and hand detection to frames | `frame`, OpenCV, MediaPipe |
| `bus.py` | One bounded queue per consumer, with its drop policy | `frame` |
| `smoothing.py` | Steadier landmarks for display | `frame` |
| `renderer.py` | A frame and its image to a picture | `frame`, `transform`, OpenCV, MediaPipe |
| `preview.py` | The window, keys and threads | all of the above |

`bus.py`, `smoothing.py` and `transform.py` know nothing about cameras, models
or windows. A new consumer needs only `frame.py` and `bus.py`.

## Threads

| Thread | Work | Must not |
| --- | --- | --- |
| Capture | Read the camera, run detection, publish | Wait for a consumer |
| Main | Smooth, draw, show, read keys | Touch the camera or the model |

macOS allows windows only on the main thread, so capture runs on the other one.
The two share the bus and the image buffer, which hold their locks only to store
or take an item.

## Adding a consumer

Subscribe a queue to a bus and pass that bus to the preview. The consumer runs on
its own thread and ends when the preview does.

```python
bus = FrameBus()
frames = bus.subscribe(RingBuffer(capacity=90))
threading.Thread(target=classify, args=(frames,)).start()
run(camera, landmarker, PreviewWindow(), bus)
```

## Decisions

| Record | Decision |
| --- | --- |
| [0002](adr/0002-mediapipe-version.md) | MediaPipe 1.5.0, one result per image |
| [0003](adr/0003-mirror-convention.md) | Detect on the unmirrored image |
| [0004](adr/0004-consumer-drop-policies.md) | Each consumer owns its drop policy |
| [0005](adr/0005-preview-images.md) | Images travel beside frames, not in them |
| [0006](adr/0006-preview-smoothing.md) | Smooth in the preview, two frames late |
| [0007](adr/0007-gpu-detection.md) | Detect on the GPU, fall back to the CPU |
| [0008](adr/0008-serializable-contract.md) | Frames can be sent to another process |

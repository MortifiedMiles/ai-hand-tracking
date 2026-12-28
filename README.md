# articulate

Real-time hand landmark tracking from the macOS camera, built around a typed
frame contract that decouples capture from consumers.

The visible output is a mirrored preview with dots at each of the 21 hand
landmarks and lines along the bones. The actual work is the seam underneath it:
renderers, sign-language recognition and gesture control are *consumers* of one
landmark stream, not forks of one pipeline.

## Status

Honest accounting of what runs today.

| Stage | State |
| --- | --- |
| 0 — Spike | **Done.** Settled by the stage 2 webcam run; see ADRs 0002 and 0003. |
| 1 — Contract | **Done.** `LandmarkFrame`, `HandObservation`, coordinate transforms. 27 tests passing. |
| 2 — Producer | **Done.** Webcam to `LandmarkFrame`; 200-frame check passes with zero, one and two hands. |
| 3 — Consumer bus | **Done.** One bounded queue per consumer, each with its own drop policy; see ADR 0004. |
| 4 — Renderer | Pixel tests pass and the live window tracks real hands. Smoothing not yet checked on one. |
| 5 — Harden | Not started. |

See [docs/plan.md](docs/plan.md) for each stage's goal and acceptance check.

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest tests/ -q     # 114 passed
```

For the live preview, download the hand landmarker model once, then run it from an app
that macOS allows to use the camera, such as Terminal. Press Esc or q to quit.

```bash
curl -fLO https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python -m articulate.preview
```

The tests need no camera; the producer tests use a fake one. That is deliberate — they
run in about a second and catch every coordinate bug the project will have.

## Design

Hand landmark detection is a commodity: MediaPipe's Hand Landmarker returns 21
3D landmarks and handedness per hand in real time, and drawing them is about
fifty lines. The part worth designing is the contract between producing those
landmarks and consuming them.

```
capture → landmarker → LandmarkFrame → ┬→ renderer       (latest only)
                           ▲           ├→ classifier     (ring buffer)
                      the contract     └→ controller      (latest + state)
```

Three decisions make that contract hold up:

**It is a time series, not a stream of events.** An empty `hands` tuple is a
valid frame. If frames were published only when hands are present, a temporal
consumer could not distinguish "the sign ended" from "frames were dropped" —
both would look like a gap.

**`seq` and `capture_ts_ns` are both required.** A timestamp says *when*; only a
sequence counter says whether anything is *missing*. A slow frame and four
dropped frames produce similar timestamps and very different data.

**Coordinate space is explicit.** Normalized coordinates are relative to the
image the model saw, which is frequently not the surface being drawn on. The
frame carries `source_size` and `mirrored`; the renderer states its own mirror
convention, and a flip happens exactly when the two disagree.

Each consumer owns its own drop policy, which is why they get queues rather than
callbacks. A renderer falling behind should skip to the newest frame. A
classifier falling behind must *not* — silently dropping frames mid-sign
corrupts the window it is classifying. One frame rate, three appetites.

## Coordinate spaces

| Space | Units | Origin | Consumer |
| --- | --- | --- | --- |
| Normalized image | 0–1 of source w/h | image top-left | wire format only |
| Pixel | pixels of draw surface | surface top-left | renderer |
| World | metres | hand's geometric centre | classifiers |
| Canonical | unitless | wrist, axis-aligned | sign recognition |

MediaPipe provides the first and third. World coordinates are already
hand-centred and therefore translation-invariant, which is why a classifier
should start from them rather than reconstructing invariance from normalized
coordinates. Canonical space is a derivation from world space, so adding it is
consumer-side work rather than a contract change.

## Repository layout

```
articulate/frame.py       LandmarkFrame, HandObservation — the contract
articulate/transform.py   Coordinate conversion, mirror reconciliation
articulate/producer.py    Webcam and MediaPipe to LandmarkFrame
articulate/bus.py         Fan-out to consumers, one drop policy each
articulate/renderer.py    Draws landmarks on the camera image; no window
articulate/smoothing.py   Steadies the drawn landmarks; consumer-side only
articulate/preview.py     Live mirrored window
tests/test_frame.py       Contract tests; no hardware required
tests/test_producer.py    Producer tests with a fake camera and landmarker
tests/test_bus.py         Backpressure and drop-policy tests
tests/test_renderer.py    Landmarks at known positions, checked pixel by pixel
tests/test_smoothing.py   Jitter, lag and hand matching on synthetic motion
tests/test_preview.py     Preview wiring with a fake camera and window
docs/plan.md              Six stages with acceptance checks
docs/adr/                 Architecture decision records
```

## License

MIT

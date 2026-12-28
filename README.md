# articulate

[![tests](https://github.com/MortifiedMiles/ai-hand-tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/MortifiedMiles/ai-hand-tracking/actions/workflows/tests.yml)

Real-time hand tracking from a Mac's webcam. It finds 21 landmarks on each of two
hands, draws them on a live mirrored preview, and feeds the same stream to any
number of other consumers without letting a slow one hold up the camera.

![The preview tracking two drawn hands](docs/preview.png)

## Results

| Measure | Result |
| --- | --- |
| Frame rate | 29.6 frames per second |
| Camera to screen | 83 ms median, 88 ms p95 |
| Frames skipped by the preview | 8 of 982 |
| Shake where fingers overlap | About 60% lower than with a One Euro filter alone |

The first three come from one 33 second webcam run at 1280x720 on an Apple M1
with macOS 27.3.1, with up to two hands in view. Camera to screen is measured
from the image reaching the program to handing the picture to the window. It
includes a deliberate two-frame delay that steadies the drawing. The shake figure
compares the two filters on one recorded session;
[ADR 0006](docs/adr/0006-preview-smoothing.md) has the method.

## Quickstart

Requires a Mac with Apple silicon and Python 3.11 to 3.13.

```bash
git clone https://github.com/MortifiedMiles/ai-hand-tracking.git
cd ai-hand-tracking
python3 -m venv .venv && source .venv/bin/activate
pip install --only-binary=:all: -r requirements.txt
```

Download the hand landmarker model once, then start the preview from an app that
macOS allows to use the camera, such as Terminal.

```bash
curl -fLO https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python -m articulate.preview
```

| Key | Action |
| --- | --- |
| `i` | Show or hide the status line |
| `s` | Turn smoothing on or off |
| `Esc` or `q` | Quit |

The preview uses the Mac's own camera, never a nearby iPhone. To use another
camera, pass its name: `--camera "Studio Display Camera"`.

## Tests

```bash
pytest -q
ruff check . && ruff format --check .
```

The tests need no camera, model file or window. They cover the frame contract,
landmark positions pixel by pixel, backpressure from stalled consumers, the
smoothing, and the preview's wiring.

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
tests/test_smoothing.py   Jitter, trailing, overlap and hand matching
tests/test_preview.py     Preview wiring with a fake camera and window
docs/architecture.md      Diagram, modules, threads, adding a consumer
docs/plan.md              The original build plan, with acceptance checks
docs/adr/                 Architecture decision records
```

## How Was This Built

I built this project with Claude Code as my coding assistant. I directed the work stage by stage, made the scope and design decisions, and tested each live version on my own Mac. Claude wrote much of the code and tests. Its commits are credited as co-authored, and the design decisions are recorded in docs/adr. This was my first major project with a coding assistant.

## License

MIT

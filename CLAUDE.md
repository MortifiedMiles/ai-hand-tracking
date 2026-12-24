# articulate

Real-time hand landmark tracking with a stable frame contract. Hand detection is
a library call; the contract between producer and consumers is the project.

## Commands

- `PYTHONPATH=. pytest tests/ -q` — contract tests. No camera needed. Must stay green.
- `python spike_stage0.py` — stage 0 spike. Throwaway; gitignored.

Build order and acceptance checks live in `docs/plan.md`. A stage is done when
its check passes and the output has been seen, not when the code exists.

## The contract

`LandmarkFrame` is immutable, self-describing, and shared across threads without
copying. Treat these as invariants rather than preferences:

1. **An empty `hands` tuple is a valid frame.** Never skip publishing when no
   hands are detected — that destroys the time series and makes "sign ended"
   indistinguishable from "frames dropped".
2. **`seq` increments once per emitted frame, empty ones included.** It is the
   only way a consumer detects dropped frames; timestamps cannot do this.
3. **Timestamps come from `time.monotonic_ns()`, never the wall clock.** This is
   a laptop: it sleeps, it resumes, NTP adjusts it. A wall clock can run
   backwards mid-session.
4. **Landmark arrays stay read-only.** `frozen=True` only stops attribute
   rebinding; `_validate_points` sets `writeable = False` so one consumer's
   in-place normalization cannot corrupt another's read.
5. **`source_size` is the size of the image given to the model**, not the
   camera's native resolution. Those diverge the moment you downscale for speed.

## What does not belong in the contract

Adding any of these couples every consumer to a decision that is not theirs:

- Image or frame buffers. 1280×720×3 is 2.7 MB per frame, and the renderer can
  get pixels by its own path.
- Derived gestures (`is_pinching`, `gesture: str`). Gesture recognition is a
  consumer. Putting it in the producer makes every new gesture a contract change.
- Confidence thresholding. Pass `handedness_score` through raw and let each
  consumer decide.
- A hardcoded bone connection list. Import MediaPipe's `HAND_CONNECTIONS`.

## Conventions

- The producer must never block on a slow consumer. Bounded queues only.
- Each consumer owns its drop policy. Do not impose one centrally.
- Keep `LandmarkFrame` serializable — plain fields, no live object references —
  so splitting into processes later is a transport change, not a redesign.
- Any reported latency figure states how it was measured and over how many
  frames. A bare millisecond number is not a result.

## Open decisions

Recorded in `docs/adr/` as they are settled. Outstanding:

- Which MediaPipe version initializes reliably on this machine (stage 0).
- Handedness label versus mirrored-preview side (stage 0, determined empirically).
- Drop policy bounds per consumer (stage 3).

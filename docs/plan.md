# Build plan

Six stages, sequenced by **risk** rather than by dependency. The instinct is to
build bottom-up; this order front-loads the things that could invalidate the
design, so they surface in hour one instead of week two.

Every stage has an acceptance check you can run. A stage is not done because the
code exists — it is done when its check passes and you have seen the output.

Commit after each stage. A bad trajectory then becomes `git checkout .` rather
than an argument.

---

## Stage 0 — Spike (throwaway)

**Goal.** Answer four questions that no amount of design settles:

1. Does MediaPipe initialize on this Python and this Mac, and with which delegate?
2. Does the camera open under this macOS version's permission model?
3. Which handedness label corresponds to which side of a mirrored preview?
4. What is the real capture-to-callback latency?

**Acceptance check.** `python spike_stage0.py` prints the installed MediaPipe
version, then a line per frame with sequence, latency in ms, hand count,
handedness, and which half of the frame that hand occupies. Run it, wave one
hand, read the output.

**Constraints.** One file. No classes, no modules, no config, no error handling
beyond what's needed to see a failure. This file is gitignored and gets deleted.

**Prompt.**

> Run `spike_stage0.py`. Report the actual output including latency numbers and
> the handedness-versus-screen-side mapping. If MediaPipe's Tasks API has moved
> since this was written, fix the call sites against the installed version and
> tell me what changed. If you cannot run it, say so rather than describing what
> it would print.

**Then.** Write `docs/adr/0002-mediapipe-version.md` recording the version that
works and the one that didn't. Write `docs/adr/0003-mirror-convention.md`
recording the handedness mapping you observed. Delete the spike.

---

## Stage 1 — Contract — **done**

**Goal.** `LandmarkFrame` and `HandObservation`, plus the normalized-to-pixel
transform, with no camera and no MediaPipe involved.

**Acceptance check.** `PYTHONPATH=. pytest tests/ -q` — 27 passing.

**Why first.** The contract is what three future subprojects depend on, and this
is the only moment when changing it is free. The coordinate tests here catch
every transform bug the project will ever have, and they run in milliseconds
without hardware.

**Then.** Run the `code-reviewer` subagent on `articulate/` in a fresh session,
before anything consumes it. This is the highest-leverage review point in the
project.

---

## Stage 2 — Producer

**Goal.** `articulate/producer.py` — capture frames, run the landmarker, emit
`LandmarkFrame` objects to a callback. Nothing draws yet.

**Acceptance check.** A throwaway consumer that prints `seq`, `latency_ms`,
`len(hands)`, and `gap_since(previous)` for 200 frames. Read it for: latency
stable, gaps mostly zero, and **empty frames appearing when you move your hands
out of view** rather than the stream going silent.

**Constraints.** The producer does not threshold on confidence, does not compute
gestures, and does not touch pixels beyond what the model needs. `seq` increments
once per emitted frame including empty ones. Timestamps come from
`time.monotonic_ns()`.

**Prompt.**

> Implement the producer. Before the implementation, write the throwaway
> consumer that will verify it, and tell me what healthy output looks like —
> specific ranges for latency and gap counts. Then run it for 200 frames and
> show me the real output. I want to see empty frames in that output.

**Then.** `code-reviewer` on the producer. Thread handoffs are where the
non-obvious bugs live and they do not show up in a preview window.

---

## Stage 3 — Consumer bus

**Goal.** `articulate/bus.py` — a bounded queue per consumer, each with its own
drop policy. Latest-only for the renderer, lossless ring buffer for a temporal
consumer, latest-plus-state for a controller.

**Acceptance check.** A test that drives the bus with a synthetic producer
faster than consumers can drain, and asserts: the latest-only consumer always
sees the newest frame and never blocks the producer; the ring-buffer consumer
either sees contiguous frames or can detect its gap via `gap_since`; the
producer's publish call never blocks longer than a set bound.

**Constraints.** The producer must not block on a slow consumer. No unbounded
queues. The bus is tested with a synthetic producer — no camera.

**Prompt.**

> Implement the bus. Write the backpressure test first: a producer emitting
> faster than consumers drain, asserting the producer never blocks and each
> consumer's policy holds. Then implement. Run it and show me the output,
> including what happens when a consumer stalls entirely.

---

## Stage 4 — Renderer

**Goal.** A mirrored preview window with dots at each of the 21 landmarks and
lines along the bones, distinguishing the five fingers.

**Acceptance check.** Two of them, and the headless one matters more:

1. **Headless.** Render one synthetic frame with landmarks at known normalized
   positions into an array, and assert the dots land at the expected pixels.
   Repeatable, runs in CI, catches coordinate regressions forever.
2. **Visual.** Open it and look at your hand.

**Constraints.** Import MediaPipe's `HAND_CONNECTIONS` rather than hardcoding
21 edge pairs — a hand-rolled list gets one edge wrong, looks fine at a glance,
and invents a constant that can disagree with the model. Colour the five finger
chains distinctly. The renderer reads only from its queue, never from the
producer directly.

**Prompt.**

> Implement the renderer. Write the headless pixel-assertion test first, using
> synthetic landmarks at positions I can verify by arithmetic. Then implement
> the live preview. Show me the headless test output; I will check the live
> window myself.

---

## Stage 5 — Harden and document

**Goal.** The things that turn a demo into a foundation.

**Acceptance check.** Each of these, demonstrated rather than claimed:

- Window resize does not misplace landmarks (surface size differs from source).
- Hands leaving and re-entering the frame produces empty frames, not a stall.
- A deliberately stalled consumer does not degrade the preview.
- `pytest` green; `ruff check` and `ruff format --check` clean.
- `README.md` quickstart commands run in a clean checkout.
- `docs/architecture.md` diagram matches the code that exists.
- ADRs written for: MediaPipe version, mirror convention, drop policy, and the
  decision to keep the contract serializable.

**Prompt.**

> Go through the stage 5 checklist one item at a time. For each, show me the
> command and its actual output. Do not mark an item done on the basis that the
> code looks correct.

---

## What comes after

The subprojects are additive by construction — each is a new consumer, not a
change to the pipeline:

- **ASL recognition** reads the ring-buffer queue and derives canonical space
  (world coordinates rotated so wrist-to-middle-MCP aligns to a fixed axis,
  scaled by a reference bone length) so the same sign reads identically at any
  distance or tilt. Note that ASL also carries grammar in non-manual markers —
  facial expression, head position — so this will eventually need more than
  hands.
- **Gesture control** reads the latest-plus-state queue and needs macOS
  accessibility permissions, which is a good argument for making it a separate
  process when the time comes.

Neither requires touching capture, detection, or the contract. That is the test
of whether stage 1 was designed correctly.

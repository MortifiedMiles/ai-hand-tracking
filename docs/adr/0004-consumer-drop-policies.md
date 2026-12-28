# 4. Consumer drop policies

Date: 2026-12-28

## Status

Accepted

## Context

Consumers want different things when they fall behind. A renderer should skip to
the newest frame, a sign classifier needs contiguous frames or an honest gap,
and a controller needs the newest frame without missing that a hand let go.
None of them may slow the producer, which runs inference on the capture thread
and has about 33 ms per frame at 30 fps.

## Decision

Each consumer owns a bounded queue, and the queue's type is its policy.

| Queue | Holds | When the consumer falls behind |
| --- | --- | --- |
| `LatestFrame` | 1 frame | older frames are replaced |
| `RingBuffer` | `capacity` frames, set by the consumer | the oldest is dropped; `gap_since` shows it |
| `LatestState` | 1 frame and a summary | replaced frames are counted, and `absent` lists sides missing from any of them |

`capacity` has no default. It depends on the consumer's window and how long it
can pause: at 30 fps, 90 frames cover a 3 second pause.

The plan says "latest-plus-state" without defining the state. It is read here as
hand presence, because a hand that vanishes and returns between two reads is
otherwise invisible to a controller holding a drag. Gestures stay out of it.

## Consequences

"Lossless" means lossless up to `capacity`. An unbounded queue would avoid loss
but grow without limit when a consumer stalls.

`publish` takes each queue's lock to store one frame. Consumers never hold that
lock while they work, so a stalled consumer costs the producer nothing extra.

The queues are for threads in one process. Splitting into processes would need a
different queue behind the same `put` and `get`.

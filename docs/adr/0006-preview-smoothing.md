# 6. Preview smoothing

Date: 2026-12-28

## Status

Accepted

## Context

The model's landmarks shake, most where fingers overlap or nearly touch. A
filter that only sees the past must trade shake against dots that trail a moving
hand.

Designs were compared on one 54 second webcam recording of 2,622 hand
observations (coordinates only), split into alternating 4 second blocks. Shake
is the RMS second difference, in pixels at 720p, of slow joints within 0.15 palm
lengths of another finger. Trailing is the median distance of joints moving at
0.3 to 1 image height per second from a centred, non-causal smoothing of the
same recording. There is no ground truth, so neither figure measures accuracy.

| Design | Shake, block sets A / B | Trailing, A / B |
| --- | --- | --- |
| None | 7.4 / 11.3 | 4.2 / 3.7 |
| One Euro filter, no delay | 2.2 / 4.0 | 10.1 / 9.2 |
| Chosen: two-frame delay | 0.9 / 1.6 | 5.5 / 6.7 |

## Decision

Smooth in the preview, not in the producer. Show each frame two frames late, and
use those two frames for a three-sample median and a backward correction around
a One Euro filter. Smooth joints near another finger harder.

## Consequences

The preview runs about 67 ms later at 30 fps. The dots are drawn on their own
image, so this shows as a later picture and not as trailing dots.

The delay suits a preview. A gesture controller should not use this smoother
without weighing the added latency.

Smoothing steadies the model's guess. It cannot correct a finger the model
places wrongly while it is hidden.

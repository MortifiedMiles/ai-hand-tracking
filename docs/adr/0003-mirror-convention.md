# 3. Mirror convention

Date: 2026-12-27

## Status

Accepted

## Context

MediaPipe labels each hand left or right, and whether that label matches the
person's actual hand depends on whether the image was mirrored first.

Observed with mediapipe 1.5.0 on unmirrored webcam images: with the right hand
raised alone, all 103 frames were labelled "right", with the wrist at x between
0.05 and 0.17, the image's left side. That is where an unmirrored camera puts a
person's right hand. A hand on the other side of the image was labelled "left"
in 46 frames.

## Decision

Give the model the unmirrored image and publish `mirrored=False`. Pass its
handedness label through unchanged, apart from lowercasing it.

## Consequences

`handedness` means the person's own hand. A selfie-style preview flips the
coordinates when it draws, through `surface_mirrored=True`, and must not swap
the labels.

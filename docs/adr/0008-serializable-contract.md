# 8. Serializable frame contract

Date: 2026-12-28

## Status

Accepted

## Context

Consumers run as threads today. Gesture control will need macOS accessibility
permission, which is a reason to give it its own process later. That should be a
change of transport and not of the contract.

`LandmarkFrame` holds only plain fields and arrays, so it could already be
pickled. A test showed that the copy broke the contract: numpy does not pickle
the read-only flag, and unpickling a frozen dataclass skips the validation that
sets it, so the landmark arrays arrived writeable.

## Decision

Keep `LandmarkFrame` free of live objects such as images, locks and callbacks.
`HandObservation` rebuilds itself through its constructor when unpickled, so its
arrays are validated and read-only on the other side too.

## Consequences

A process boundary needs a new queue behind the same `put` and `get`, and no
change to consumers.

Pickle must only be used between processes this project starts. Unpickling data
from an untrusted source can run arbitrary code.

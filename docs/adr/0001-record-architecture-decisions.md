# 1. Record architecture decisions

Date: 2026-12-24

## Status

Accepted

## Context

This project is a foundation intended to carry subprojects — sign-language
recognition, gesture-driven screen control — that do not exist yet. Decisions
made now constrain those, and the reasoning behind a decision decays faster than
the decision itself. Six months on, the code says *what* was chosen and nothing
says *why*, or what was rejected.

Library choices here are also genuinely contested. MediaPipe ships an arm64
macOS wheel but is classified alpha, and at least one project reported a 1.x
Tasks graph failing to initialize on Apple Silicon. "We pinned this version"
without "because that one aborts on M-series" is a decision someone will
unknowingly reverse.

## Decision

Record each significant architectural decision as a numbered Markdown file in
`docs/adr/`, following Michael Nygard's format: context, decision, consequences.

A decision is significant if reversing it would require changing more than one
module, or if a reasonable engineer would ask "why not the other thing?".

Superseded decisions are not deleted. They are marked superseded with a pointer
to the record that replaced them.

## Consequences

The reasoning survives the author's memory, and a reviewer can read the
decision history before the source.

The cost is a few minutes per decision and the discipline to write the record
when the decision is made rather than afterwards — reconstructed reasoning is
reconstructed, and tends to be flattering.

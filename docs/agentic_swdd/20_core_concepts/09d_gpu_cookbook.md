<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Core concept — GPU cookbook `[RETIRED]`

The GPU route of Phase 2 and the whole Vulkan side of the program were removed on 2026-11-30 ([D-897](../40_decisions.md#d-897)). Phase 2 has one implementation now, the join on the processor ([`10_pipeline/04_prover.md`](../10_pipeline/04_prover.md), *Phase 2: the join*). The join was faster than the GPU route in every main batch: on the branch run ENT2 of run `main` the prover seconds were Peano 6.1 against 7.3, Gauss 4.0 against 4.7, FTA1 46.3 against 50.1, FTA2 44.3 against 52.9, ENT1 22.6 against 51.3 and ENT2 25.4 against 35.5, and the whole run took 737.9 s against 780.7 s; HWD1 took 45.1 s against 65.3 s. Two routes also meant that every firing rule existed twice, once on the host and once in Slang, and the two routes differed in their proof histories.

The last version of the route, with this cookbook in full, is the Git tag `gpu-hash-route-last`. The decision entry [D-897](../40_decisions.md#d-897) lists what was removed and what stayed.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)

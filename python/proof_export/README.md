# GL Peano, Gauss, and FTA proof export to Lean 4

`proof_export` converts a processed GL proof graph into a typed,
backend-neutral certificate and renders that certificate as a Lean 4 project.
It does not invoke GL.

**Inside the run.** The export is a pipeline stage (`python/proof_export/live.py`):
the full run (`python main.py`) exports, for every branch of the run's tree, the
Peano, Gauss and FTA-anchor theorems of that branch's processed theorem list as
one connected Lean project and kernel-checks it: the first branch's in
`files/runs/<run>/full_proof_graph/lean_export/`, every other branch's in
`lean_export_<tip>/` beside it. The FTA certificate covers every batch on the
FTA anchor (in run `main`: FTA1, FTA2, ENT1 and ENT2 on the first branch; FTA1,
FTA2 and HWD1 on the second); it depends on the same run's Peano and Gauss
certificates, and its Lean module calls their proved theorems. The selection is
derived from the run — the anchor blocks of `global_theorem_list.txt`, the
computed theorem-list hash, cited theorems resolved by content
(alpha-equivalence or registry-independent base form) — so nothing is pinned by
hand for a run. `python/proof_export/nat.py` proves the anchors on Lean's natural
numbers, supplies induction from `Nat.rec`, and instantiates every public
theorem; the single default Lake target includes all those instances. The
folder holds the selections, the certificates under `certificates/<kind>/`, a
complete Lake project with the generated modules and manifests, and
`kernel_check.log`; every HTML chapter of the main proof graph links its Lean
twin (`chapter<N>_lean.html`). The incubator graph is not exported. The development shortcut (`python main.py
--shortcut`) produces no Lean export. The stage needs `lake` on the PATH or
under `ELAN_HOME/bin` (default `~/.elan/bin`); without a toolchain the run
prints one notice and produces no Lean export. Kernel-check children receive
explicit `ELAN_HOME`, preserving a configured override or defaulting to
`~/.elan`, so elan does not rely on implicit home-directory discovery. This
changes neither the project's toolchain pin nor the rule that a kernel failure
fails the run. Inside the pipeline the check runs in the background while the
main HTML renders and the main graph is verified; the run waits for it at the end.
Lake keeps its build folder `.lake/` between runs and rebuilds only the modules
whose sources or imports changed; `python main.py --fresh-lean` removes it first.
The export folder is the release's Lean package: a release commits it with
its other proofs and also packs it into the proof archive. Outside a release
commit the repository tracks only the project skeleton (`lean_export/` at the
repository root), never a generated export.

The exported object theory uses ordinary types: one abstract carrier `α`, sets
as `α → Prop`, binary relations as `α → α → Prop`, and ternary relations as
`α → α → α → Prop`. Lean itself is founded on dependent type theory, but no GL
value becomes a Lean type and the export defines no term-indexed type family.

**What a run exports.** Every Peano source index of the run's proof graph,
every Gauss main source and every FTA source, with an empty exclusion list;
each later certificate pins the earlier certificates' hashes and the theorems
it cites. Counts follow the run (v0.13.0: 67 Peano, 33 Gauss and 132 FTA
theorems; the `main` landing gate of 2026-12-01: 471 FTA-anchor theorems on the
first branch, 410 on the HWD1 branch); nothing is pinned ahead of it.

Integration and OR scopes are emitted as ordinary universally quantified
implications: Gauss and FTA chapters always record their scope contexts, a
Peano chapter when one of its rows stands in a scope (a supplied conclusion
proved by OR integration, for example). GL existence compacts remain propositions: the renderer builds a
set-comprehension or relation-lambda witness for each `reformulated statement`
theorem and proves its defining predicate. No GL existence axiom or dependent
GL type family is introduced.

**Manual export.** `python -m proof_export.export_lean`, run in `python/`, still renders one
hand-written selection against a processed graph (`--selection`,
`--proof-graph`, `--config`, `--gl-binary`, `--certificate-output`,
`--lean-project`); the selections a run writes (`selection_peano.json`,
`selection_gauss.json`, `selection_fta.json`) are the reference shape.

Check the renderer contract and a run's Lean project:

```powershell
python -m unittest tests.test_proof_export_lean -v
Set-Location files\runs\main\full_proof_graph\lean_export
lake build
```

The Lean toolchain is pinned in `lean_export/lean-toolchain`, which every
export copies. The build must contain no `sorry`, `admit`, `axiom`, `opaque`,
or `unsafe` shortcut. Peano induction is an explicit theorem premise named
`relationalInduction`; it is not introduced as an axiom or hidden inside the
compiled anchor. FTA carries the same premise as an explicit
`AnchorFTA`-indexed schema, so a zero-argument compiled proposition can
introduce an arbitrary FTA context and replay its earlier theorem there. The
renderer and all generated proof modules contain no `grind`: induction typing,
base, successor, induction-hypothesis, and final composition steps apply their
named premises explicitly.

The renderer tests that read a run export are skipped on a host that has none.
Tests that kernel-check generated Lean files use the `lean` beside the Lake
the export would find (`PATH`, then `ELAN_HOME/bin`, default `~/.elan/bin`)
and are skipped on a host without a Lean toolchain.

The official release requires the full run's connected export with a green
`kernel_check.log`, re-runs `lake build` in it, runs the contract suite, and
publishes the folder with the release's other proofs in the repository and in
the proof archive attached to the release's tag (`GL_proofs_<version>.zip`),
checking that both carry it byte for byte. Neither
includes the rebuildable `.lake/` cache.

`zoom in` rows replay as explicit scope inheritance from one exact local parent
step. The child expression is unchanged; the parent scope and proof stay explicit.
The Lean renderer reuses that cited proof under the child context, including its
parameters and witness guards, without proof search or a new axiom.

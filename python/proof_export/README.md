# GL Peano, Gauss, and FTA proof export to Lean 4

`proof_export` converts a processed GL proof graph into a typed,
backend-neutral certificate and renders that certificate as a Lean 4 project.
It does not invoke GL.

**Inside the run.** The export is a pipeline stage (`python/proof_export/live.py`):
a full run (`python main.py`) or a branch run (`--branch <tip>`) exports, for
every branch it runs, the Peano, Gauss and FTA-anchor theorems of that branch's
processed theorem list as one connected Lean project inside the branch's proof
book, `files/runs/<run>/books/<tip>/lean_export/`, and kernel-checks it. The FTA
certificate covers every batch on the FTA anchor (in run `main`: FTA1, FTA2,
ENT1 and ENT2 on branch ENT2; FTA1, FTA2, HWD1, HWD2 and HWD3 on branch HWD3;
FTAD on branch FTAD); it depends on the same run's Peano and Gauss
certificates, and its Lean module calls their proved theorems. A branch must
have theorems on each of these three anchors and on no other main anchor; the
export stops the run otherwise. The selection is derived from the run — the
anchor blocks of `global_theorem_list.txt`, the computed theorem-list hash, cited
theorems resolved by content (alpha-equivalence or registry-independent base
form) — so nothing is pinned by hand for a run. `python/proof_export/nat.py`
proves the anchors on Lean's natural numbers, supplies induction from `Nat.rec`
and strong induction from `Nat.strongRecOn`, and instantiates every public
theorem; the single default Lake target includes all those instances. The
folder holds the selections, the certificates under `certificates/<kind>/`, a
complete Lake project with the generated modules and manifests, and
`kernel_check.log`; every HTML chapter of the branch's proof book links its Lean
twin (`chapter<N>_lean.html`). The incubator graph is not exported. The development shortcut (`python main.py
--shortcut`) produces no Lean export. The stage needs `lake` on the PATH or
under `ELAN_HOME/bin` (default `~/.elan/bin`); without a toolchain the run
prints a notice and produces no Lean export. Kernel-check children receive
explicit `ELAN_HOME`, preserving a configured override or defaulting to
`~/.elan`, so elan does not rely on implicit home-directory discovery. This
changes neither the project's toolchain pin nor the rule that a kernel failure
fails the run. Inside the pipeline the check runs in the background while the
branch's main graph is verified and, for the last branch, the proof books are
written; the run waits for it before it goes on.
Lake keeps its build folder `.lake/` between runs and rebuilds only the modules
whose sources or imports changed; `python main.py --fresh-lean` removes it first.
The export folders are the release's Lean packages: a release commits them with
its other proofs and also packs them into the proof archive. Outside a release
commit the repository tracks only the project skeleton (`lean_export/` at the
repository root), never a generated export.

The exported object theory uses ordinary types: one abstract carrier `α`, sets
as `α → Prop`, binary relations as `α → α → Prop`, and ternary relations as
`α → α → α → Prop`. Lean itself is founded on dependent type theory, but no GL
value becomes a Lean type and the export defines no term-indexed type family.

**What a run exports.** Every Peano source index of the run's proof graph,
every Gauss main source and every FTA source, with an empty exclusion list;
each later certificate pins the earlier certificates' hashes and the theorems
it cites. Counts follow the run; nothing is pinned ahead of it. In the full run
of run `main` of 2026-12-25 every branch had 111 Peano and 44 Gauss theorems,
and branch ENT2 had 272, HWD3 485 and FTAD 364 FTA-anchor theorems.

Integration and OR scopes are emitted as ordinary universally quantified
implications: Gauss and FTA chapters always record their scope contexts, a
Peano chapter when one of its rows stands in a scope (a conclusion proved by OR
integration, for example). GL existence compacts remain propositions: the renderer builds a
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
Set-Location files\runs\main\books\ENT2\lean_export   # or HWD3, FTAD
lake build
```

The Lean toolchain is pinned in `lean_export/lean-toolchain`, which every
export copies. The build must contain no `sorry`, `admit`, `axiom`, `opaque`,
or `unsafe` shortcut. Induction is an explicit premise of every exported
theorem, in two forms: `relationalInduction` and, for proofs by strong
induction, `strongRelationalInduction`. Neither is introduced as an axiom or
hidden inside the compiled anchor. A compiled proposition that binds an anchor
of its own carries both premises inside that binder, so it can introduce an
arbitrary context and replay an earlier theorem there. The
renderer and all generated proof modules contain no `grind`: induction typing,
base, successor, induction-hypothesis, and final composition steps apply their
named premises explicitly.

The renderer tests that read a run export are skipped on a host that has none.
Tests that kernel-check generated Lean files use the `lean` beside the Lake
the export would find (`PATH`, then `ELAN_HOME/bin`, default `~/.elan/bin`)
and are skipped on a host without a Lean toolchain.

The official release requires the connected export of every branch of the full
run with a green `kernel_check.log`, re-runs `lake build` in each, runs the
contract suite, and publishes the folders with the release's other proofs in the
repository and in the proof archive attached to the release's tag
(`GL_proofs_<version>.zip`), checking that both carry them byte for byte. Neither
includes the rebuildable `.lake/` cache.

`zoom in` rows replay as explicit scope inheritance from one exact local parent
step. The child expression is unchanged; the parent scope and proof stay explicit.
The Lean renderer reuses that cited proof under the child context, including its
parameters and witness guards, without proof search or a new axiom.

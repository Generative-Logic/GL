"""Run non-AI symbolic competitor benchmarks for the FTAD paper.

Runs:
  - Suite A (8 cold FTA milestones, 30 s per problem per solver)
  - Suite B (25 dependency-ordered FTA steps, 30 s per step per solver)
  - Suite C (TheSy and CCLemma on Layer 1 Peano arithmetic, 60 s per task)

Solvers and parallelism:
  - Vampire 5.1.2  (SMT-LIB 2.6 with define-fun-rec, --mode portfolio
                    --schedule induction --cores 0, all available logical cores)
  - E Prover 3.6.5 (TPTP FOF, --auto-schedule=Auto --tstp-format, all available
                    logical cores, capped at the wall-clock time limit)
  - cvc5 1.5.0     (SMT-LIB 2.6 with define-fun-rec, --quant-ind; single-core
                    on Windows because portfolio mode requires POSIX <sys/wait.h>)
  - Z3 5.5.0       (SMT-LIB 2.6 with define-fun-rec; single-core on UFDT because
                    parallel cube-and-conquer targets QF_BV/SAT tactics only)
  - TheSy          (single-core symbolic theory explorer)
  - CCLemma        (single-core e-graph lemma discovery prover)

Binary resolution order for each solver:
  1. Explicit CLI flag (--vampire, --eprover, --cvc5, --z3, --thesy, --cclemma)
  2. Environment variable (VAMPIRE_BIN, EPROVER_BIN, CVC5_BIN, Z3_BIN,
     THESY_BIN, CCLEMMA_BIN)
  3. Executable on PATH (via shutil.which), or when --wsl-distro is set on
     Windows, default Linux paths under $HOME/tools/ inside that WSL distro.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
GEN = BASE / "generated"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    drive = s[0].lower()
    return f"/mnt/{drive}{s[2:]}"


def run_cmd(cmd: list[str], timeout_s: int) -> tuple[str, float, str, int]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 10)
        dt = round(time.perf_counter() - t0, 3)
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return out, dt, "finished", proc.returncode
    except subprocess.TimeoutExpired as exc:
        dt = round(time.perf_counter() - t0, 3)
        raw = exc.stdout or b""
        err = exc.stderr or b""
        out = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw) + "\n" + (
            err.decode("utf-8", "replace") if isinstance(err, bytes) else err
        )
        return out, dt, "timeout", 124


def classify_smt(solver: str, out: str, state: str, rc: int) -> str:
    low = out.lower()
    if "parse error" in low or "syntax error" in low or "user error" in low or "(error " in low or ("invalid" in low and "parse" in low):
        return "error"
    if solver == "vampire":
        if "success in time" in low or "szs status theorem" in low or "szs status unsatisfiable" in low or re.search(r"^\s*unsat\s*$", out, re.M):
            return "proved"
        if "proof not found" in low or "refutation not found" in low or "szs status timeout" in low or "time limit reached" in low or state == "timeout":
            return "timeout"
        if "termination reason: satisfiable" in low or "szs status satisfiable" in low or re.search(r"^\s*sat\s*$", out, re.M):
            return "sat_or_countermodel"
        return f"unknown_rc{rc}"
    if re.search(r"^\s*unsat\s*$", out, re.M):
        return "proved"
    if re.search(r"^\s*sat\s*$", out, re.M):
        return "sat_or_countermodel"
    if state == "timeout" or "timeout" in low or "resourceout" in low:
        return "timeout"
    if re.search(r"^\s*unknown\s*$", out, re.M):
        return "unknown"
    return f"other_rc{rc}"


def classify_eprover(out: str, state: str, rc: int) -> str:
    low = out.lower()
    if "syntax error" in low or "parse error" in low or ("eprover: " in low and "error" in low):
        return "error"
    if "szs status theorem" in low or "szs status unsatisfiable" in low or "# proof found!" in low or "% proof found!" in low:
        return "proved"
    if "szs status gaveup" in low or "szs status resourceout" in low or "szs status timeout" in low or state == "timeout" or "time limit" in low or rc == 124:
        return "timeout_or_gaveup"
    if "szs status satisfiable" in low or "szs status countersatisfiable" in low or "szs status counter satisfiable" in low:
        return "sat_or_countermodel"
    return f"other_rc{rc}"


def extract_vampire_snippet(out: str) -> list[str]:
    interesting = [
        l.strip() for l in out.splitlines()
        if any(k in l.lower() for k in ("szs status", "success in time", "proof not found", "refutation not found", "error", "termination reason"))
    ]
    if interesting:
        return interesting[-4:]
    return [l.strip() for l in out.splitlines() if l.strip()][-4:]


def extract_eprover_snippet(out: str) -> list[str]:
    interesting = [
        l.strip() for l in out.splitlines()
        if any(k in l.lower() for k in ("szs status", "proof found", "error", "failure"))
    ]
    if interesting:
        return interesting[-4:]
    return [l.strip() for l in out.splitlines() if l.strip()][-4:]


def resolve_native_bin(cli_val: str | None, env_key: str, default_name: str) -> str:
    if cli_val:
        return cli_val
    if os.environ.get(env_key):
        return os.environ[env_key]
    found = shutil.which(default_name)
    if found:
        return found
    return default_name


def detect_metadata(args: argparse.Namespace) -> dict:
    host_cores = os.cpu_count()
    linux_cores = host_cores
    if args.wsl_distro:
        p = subprocess.run(["wsl", "-d", args.wsl_distro, "--", "nproc"], capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip().isdigit():
            linux_cores = int(p.stdout.strip())
    env_linux = f"WSL2 {args.wsl_distro}" if args.wsl_distro else platform.system()
    env_native = platform.system()
    return {
        "host_logical_processors": host_cores,
        "linux_logical_processors": linux_cores,
        "smt_encoding": "SMT-LIB 2.6 UFDT with native algebraic datatypes Nat/ListNat and define-fun-rec (add, mul, prod, in_list, prime_list, noninc)",
        "tptp_encoding": "Pure first-order TPTP FOF without induction schema",
        "solvers": {
            "vampire": {
                "version": "5.1.2",
                "environment": env_linux,
                "cores": linux_cores,
                "flags": "--input_syntax smtlib2 --mode portfolio --schedule induction --cores 0 -t <timeout_s>",
            },
            "eprover": {
                "version": "3.6.5",
                "environment": env_linux,
                "cores": linux_cores,
                "flags": "--auto-schedule=Auto --tstp-format --cpu-limit=<timeout_s> (wall-clock cap timeout -k 3 <timeout_s>)",
            },
            "cvc5": {
                "version": "1.5.0",
                "environment": env_native,
                "cores": 1,
                "flags": "--quant-ind --tlimit=<timeout_ms>",
                "single_core_reason": "Windows build lacks POSIX <sys/wait.h> for --use-portfolio; individual --quant-ind search is single-threaded",
            },
            "z3": {
                "version": "5.5.0",
                "environment": env_native,
                "cores": 1,
                "flags": "-T:<timeout_s>",
                "single_core_reason": "Z3 parallel cube-and-conquer targets QF_BV/SAT tactics only; quantified UFDT runs single-threaded",
            },
            "thesy": {"environment": env_linux, "cores": 1},
            "cclemma": {"environment": env_linux, "cores": 1},
        },
    }


def make_linux_cmd(args: argparse.Namespace, bash_script: str) -> list[str]:
    if args.wsl_distro:
        return ["wsl", "-d", args.wsl_distro, "--", "bash", "-lc", bash_script]
    return ["bash", "-lc", bash_script]


def to_linux_path(args: argparse.Namespace, p: Path) -> str:
    return win_to_wsl(p) if args.wsl_distro else str(p.resolve())


def run_prover_suite(args: argparse.Namespace, suite_name: str, timeout_s: int, only_stems: set[str] | None = None) -> dict:
    smt_files = sorted((GEN / suite_name / "smt").glob("*.smt2"))
    tptp_files = sorted((GEN / suite_name / "tptp").glob("*.p"))
    if only_stems is not None:
        smt_files = [f for f in smt_files if f.stem in only_stems]
        tptp_files = [f for f in tptp_files if f.stem in only_stems]
    results: dict[str, list[dict]] = {"vampire": [], "cvc5": [], "z3": [], "eprover": []}

    vampire_bin = args.vampire or os.environ.get("VAMPIRE_BIN") or ("$HOME/tools/vampire/vampire" if args.wsl_distro else resolve_native_bin(None, "VAMPIRE_BIN", "vampire"))
    eprover_bin = args.eprover or os.environ.get("EPROVER_BIN") or ("$HOME/tools/eprover_install/bin/eprover" if args.wsl_distro else resolve_native_bin(None, "EPROVER_BIN", "eprover"))
    cvc5_bin = resolve_native_bin(args.cvc5, "CVC5_BIN", "cvc5")
    z3_bin = resolve_native_bin(args.z3, "Z3_BIN", "z3")

    for f in smt_files:
        name = f.stem
        lf = to_linux_path(args, f)

        # Vampire 5.1.2 (SMT-LIB 2.6 + define-fun-rec + multicore induction portfolio)
        out, dt, st, rc = run_cmd(
            make_linux_cmd(args, f'timeout -k 3 {timeout_s + 5} "{vampire_bin}" --input_syntax smtlib2 --mode portfolio --schedule induction --cores 0 -t {timeout_s} "{lf}"'),
            timeout_s + 8,
        )
        verdict = classify_smt("vampire", out, st, rc)
        results["vampire"].append({"problem": name, "status": verdict, "seconds": dt, "rc": rc, "snippet": extract_vampire_snippet(out)})
        print(f"[{suite_name}] vampire  {name:26s} -> {verdict:18s} ({dt:6.3f}s)", flush=True)

        # cvc5 1.5.0 (--quant-ind, single-core on Windows)
        out, dt, st, rc = run_cmd(
            [cvc5_bin, "--quant-ind", f"--tlimit={timeout_s * 1000}", str(f)],
            timeout_s + 8,
        )
        verdict = classify_smt("cvc5", out, st, rc)
        results["cvc5"].append({"problem": name, "status": verdict, "seconds": dt, "rc": rc, "snippet": out.strip().splitlines()[:4] if out.strip() else []})
        print(f"[{suite_name}] cvc5     {name:26s} -> {verdict:18s} ({dt:6.3f}s)", flush=True)

        # Z3 5.5.0 (single-core on UFDT)
        out, dt, st, rc = run_cmd(
            [z3_bin, f"-T:{timeout_s}", str(f)],
            timeout_s + 8,
        )
        verdict = classify_smt("z3", out, st, rc)
        results["z3"].append({"problem": name, "status": verdict, "seconds": dt, "rc": rc, "snippet": out.strip().splitlines()[:4] if out.strip() else []})
        print(f"[{suite_name}] z3       {name:26s} -> {verdict:18s} ({dt:6.3f}s)", flush=True)

    for f in tptp_files:
        name = f.stem
        lf = to_linux_path(args, f)
        out, dt, st, rc = run_cmd(
            make_linux_cmd(args, f'timeout -k 3 {timeout_s} "{eprover_bin}" --auto-schedule=Auto --tstp-format --cpu-limit={timeout_s} "{lf}"'),
            timeout_s + 8,
        )
        verdict = classify_eprover(out, st, rc)
        results["eprover"].append({"problem": name, "status": verdict, "seconds": dt, "rc": rc, "snippet": extract_eprover_snippet(out)})
        print(f"[{suite_name}] eprover  {name:26s} -> {verdict:18s} ({dt:6.3f}s)", flush=True)

    return results


def run_explorer_suite(args: argparse.Namespace) -> dict:
    res: dict[str, dict] = {}
    thesy_bin = args.thesy or os.environ.get("THESY_BIN") or "$HOME/tools/TheSy/target/release/TheSy"
    thesy_nat = args.thesy_nat or os.environ.get("THESY_NAT") or "$HOME/tools/TheSy/theories/nat.th"
    cclemma_bin = args.cclemma or os.environ.get("CCLEMMA_BIN") or "$HOME/tools/cc-lemma/target/release/cc-lemma"
    cclemma_add = args.cclemma_add or os.environ.get("CCLEMMA_ADD") or "$HOME/tools/cc-lemma/examples/add.ceg"
    cclemma_mtp = args.cclemma_mtp or os.environ.get("CCLEMMA_MTP") or "$HOME/tools/cc-lemma/examples/mtp.ceg"

    for label, src in [
        ("thesy_nat", thesy_nat),
        ("thesy_peano_gl", to_linux_path(args, GEN / "suite_c" / "peano_gl.th")),
    ]:
        out, dt, st, rc = run_cmd(
            make_linux_cmd(
                args,
                f'rm -rf /tmp/{label} && mkdir -p /tmp/{label} && cp "{src}" /tmp/{label}/input.th && '
                f'timeout 60 "{thesy_bin}" /tmp/{label}/input.th; '
                f'echo "---RES---"; cat /tmp/{label}/input.res.th 2>/dev/null || true',
            ),
            70,
        )
        clean_lines = [ANSI_RE.sub("", l).strip() for l in out.splitlines()]
        proved_lines = [l.split("proved:", 1)[1].strip() for l in clean_lines if "proved:" in l]
        res[label] = {
            "seconds": dt,
            "state": st,
            "exit_code": rc,
            "discovered_count": len(proved_lines),
            "sample_lemmas": proved_lines[:20],
            "tail": clean_lines[-15:] if clean_lines else [],
        }
        print(f"[suite_c] {label:18s} -> discovered={len(proved_lines)} ({dt:.3f}s, rc={rc})", flush=True)

    for label, src in [
        ("cclemma_add", cclemma_add),
        ("cclemma_mtp", cclemma_mtp),
        ("cclemma_peano_gl", to_linux_path(args, GEN / "suite_c" / "peano_gl.ceg")),
    ]:
        out, dt, st, rc = run_cmd(
            make_linux_cmd(args, f'timeout 60 "{cclemma_bin}" "{src}"'),
            70,
        )
        valid_lines = [l for l in out.splitlines() if ": VALID " in l]
        invalid_or_unknown = len(re.findall(r":\s*(?:INVALID|UNKNOWN|TIMEOUT)\b", out, re.I))
        res[label] = {
            "seconds": dt,
            "state": st,
            "exit_code": rc,
            "valid_count": len(valid_lines),
            "other_count": invalid_or_unknown,
            "output_lines": out.strip().splitlines()[:60],
        }
        print(f"[suite_c] {label:18s} -> valid={len(valid_lines)} ({dt:.3f}s, rc={rc})", flush=True)

    return res


def summarize(data: dict) -> str:
    meta = data.get("metadata", {})
    lines = [
        "# Non-AI Symbolic Competitor Benchmark Summary (Verified)",
        "",
        f"- Host logical processors: {meta.get('host_logical_processors')}",
        f"- Linux/WSL2 logical processors: {meta.get('linux_logical_processors')}",
        f"- SMT encoding: {meta.get('smt_encoding')}",
        "",
    ]
    for suite_key, title in [
        ("suite_a", "Suite A: Cold Direct FTA Milestones (30 s / problem)"),
        ("suite_b", "Suite B: Dependency-Ordered Mode-1 FTA Ladder (25 steps, 30 s / step)"),
    ]:
        if suite_key not in data:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Solver | Cores | Proved | Total | Errors | Proved Time (s) | Total Time (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        suite = data[suite_key]
        for solver in ("vampire", "cvc5", "z3", "eprover"):
            rows = suite[solver]
            proved_rows = [r for r in rows if r["status"] == "proved"]
            errors = sum(1 for r in rows if r["status"] == "error")
            proved_s = sum(r["seconds"] for r in proved_rows)
            tot_s = sum(r["seconds"] for r in rows)
            cores = meta.get("solvers", {}).get(solver, {}).get("cores", "?")
            lines.append(f"| {solver} | {cores} | {len(proved_rows)} | {len(rows)} | {errors} | {proved_s:.2f} | {tot_s:.2f} |")
        lines.append("")
    if "suite_c" in data:
        lines.append("## Suite C: Symbolic Theory Exploration & Lemma Discovery on Layer 1 Peano (60 s cap, single-core)")
        lines.append("")
        for k, v in data["suite_c"].items():
            brief = {kk: vv for kk, vv in v.items() if kk not in ("output_lines", "tail", "sample_lemmas")}
            lines.append(f"- **{k}:** `{json.dumps(brief)}`")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FTAD non-AI symbolic competitor benchmarks.")
    parser.add_argument("--preflight", action="store_true", help="Run a fast 3 s smoke test on M1, M3, L22, L23 only")
    parser.add_argument("--timeout", type=int, default=30, help="Per-problem time limit in seconds for Suites A and B (default: 30)")
    parser.add_argument("--wsl-distro", default=("Ubuntu" if platform.system() == "Windows" else None),
                        help="WSL2 distro for Linux-built solvers on Windows (set empty string to run natively)")
    parser.add_argument("--vampire", default=None, help="Path to Vampire executable")
    parser.add_argument("--eprover", default=None, help="Path to E Prover executable")
    parser.add_argument("--cvc5", default=None, help="Path to cvc5 executable")
    parser.add_argument("--z3", default=None, help="Path to Z3 executable")
    parser.add_argument("--thesy", default=None, help="Path to TheSy executable")
    parser.add_argument("--thesy-nat", default=None, help="Path to TheSy nat.th benchmark")
    parser.add_argument("--cclemma", default=None, help="Path to CCLemma executable")
    parser.add_argument("--cclemma-add", default=None, help="Path to CCLemma add.ceg example")
    parser.add_argument("--cclemma-mtp", default=None, help="Path to CCLemma mtp.ceg example")
    args = parser.parse_args()
    if args.wsl_distro == "":
        args.wsl_distro = None

    assert (GEN / "suite_a" / "smt").is_dir(), "Run generate_benchmarks.py first"
    if args.wsl_distro:
        for _ in range(3):
            p = subprocess.run(["wsl", "-d", args.wsl_distro, "--", "true"], capture_output=True)
            if p.returncode == 0:
                break
            time.sleep(2)

    meta = detect_metadata(args)
    print("METADATA:", json.dumps(meta, indent=2), flush=True)

    if args.preflight:
        data = {
            "metadata": meta,
            "suite_a": run_prover_suite(args, "suite_a", timeout_s=3, only_stems={"M1_div_trans", "M3_rem_exist"}),
            "suite_b": run_prover_suite(args, "suite_b", timeout_s=3, only_stems={"L22_prime_in_prod", "L23_noninc_head_max"}),
        }
        print(json.dumps(data, indent=2), flush=True)
        errors = sum(
            1 for sk in ("suite_a", "suite_b") for s in data[sk] for r in data[sk][s] if r["status"] == "error"
        )
        assert errors == 0, f"Preflight detected {errors} syntax/runtime errors!"
        print("PREFLIGHT PASSED: 0 syntax errors across all 4 solvers.", flush=True)
        return 0

    data = {
        "metadata": meta,
        "suite_a": run_prover_suite(args, "suite_a", timeout_s=args.timeout),
        "suite_b": run_prover_suite(args, "suite_b", timeout_s=args.timeout),
        "suite_c": run_explorer_suite(args),
    }
    (BASE / "results_competitors.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    summary = summarize(data)
    (BASE / "results_competitors.md").write_text(summary, encoding="utf-8")
    print("\n" + summary, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The run page's per-batch prover seconds are the log's `Runtime prover`, the number every ledger quotes.

`Runtime prover` (`ProofRunReporter::reportCompletion`, printed by every batch) spans the prover
run from "Prover started." to its completion report, intermittent compression included; the log
says so on its own line.  The stage-timing record `native.prover` (`run_modes.cpp`, D-533) is the
same call without its start-up stages and without the intermittent compression, which the stage
file keeps as `native.compressor.intermittent`.  The log lines and stage-timing records below are
those of the batches Peano, FTA1 and FTA2 of the full run of run hwd from the GUI on 2026-11-16
(descriptor `gui_hwd_20261116_130429`).
"""

import json
import unittest

from configurator import report

LOG = ("[fullRun] Processing Tag/Anchor: Peano\n"
       "Runtime batch preparation: 0.205308 seconds\nProver started.\nProver finished.\n"
       "Runtime prover: 8.75266 seconds\nNumber proven theorems: 178\n"
       "Runtime intermittent compression (included in prover): 1.57591 seconds\n"
       "[fullRun] Processing Tag/Anchor: FTA1\n"
       "Runtime batch preparation: 0.83592 seconds\nProver started.\nProver finished.\n"
       "Runtime prover: 46.0669 seconds\nNumber proven theorems: 547\n"
       "Runtime intermittent compression (included in prover): 6.92957 seconds\n"
       "[fullRun] Processing Tag/Anchor: FTA2\n"
       "Runtime batch preparation: 0.261172 seconds\nProver started.\nProver finished.\n"
       "Runtime prover: 61.0531 seconds\nNumber proven theorems: 92\n")

RECORDS = [
    {"batch": "Peano", "count": 1, "excluded": True, "parent": "python.pipeline", "seconds": 28.8448914, "stage": "native.conjecturer"},
    {"batch": "Peano", "count": 1, "excluded": False, "parent": "native.Peano", "seconds": 1.9235816, "stage": "native.ce_filter"},
    {"batch": "Peano", "count": 1, "excluded": True, "parent": "native.Peano", "seconds": 7.1770021, "stage": "native.prover"},
    {"batch": "Peano", "count": 4, "excluded": True, "parent": "native.Peano", "seconds": 1.5759111,
     "stage": "native.compressor.intermittent"},
    {"batch": "Peano", "count": 1, "excluded": False, "parent": "python.pipeline", "seconds": 12.908253, "stage": "native.Peano"},
    {"batch": "FTA1", "count": 1, "excluded": True, "parent": "python.pipeline", "seconds": 68.326036, "stage": "native.conjecturer"},
    {"batch": "FTA1", "count": 1, "excluded": False, "parent": "native.FTA1", "seconds": 17.0523438, "stage": "native.ce_filter"},
    {"batch": "FTA1", "count": 1, "excluded": True, "parent": "native.FTA1", "seconds": 39.1376581, "stage": "native.prover"},
    {"batch": "FTA1", "count": 3, "excluded": True, "parent": "native.FTA1", "seconds": 6.9295691,
     "stage": "native.compressor.intermittent"},
    {"batch": "FTA1", "count": 1, "excluded": False, "parent": "python.pipeline", "seconds": 74.8337337, "stage": "native.FTA1"},
    {"batch": "FTA2", "count": 1, "excluded": False, "parent": "native.FTA2", "seconds": 1.4685178, "stage": "native.ce_filter"},
    {"batch": "FTA2", "count": 1, "excluded": True, "parent": "native.FTA2", "seconds": 61.0532596, "stage": "native.prover"},
    {"batch": "FTA2", "count": 1, "excluded": False, "parent": "python.pipeline", "seconds": 67.822869, "stage": "native.FTA2"},
]
TIMING = "\n".join(json.dumps(record) for record in RECORDS)
BATCHES = ["Peano", "FTA1", "FTA2"]


class RunReportProverSecondsTests(unittest.TestCase):
    def test_the_prover_column_is_the_logs_runtime_prover(self):
        rows = report.run_report(LOG, TIMING, BATCHES, "main")["batches"]
        provers = [row["prover"] for row in rows]
        self.assertEqual(provers, [8.75266, 46.0669, 61.0531], f"the page's prover seconds are {provers}")
        self.assertEqual([row["theorems"] for row in rows], [178, 547, 92])
        # The other columns stay the stage file's.
        self.assertEqual((rows[0]["conjecturer"], rows[0]["ce_filter"], rows[0]["total"]),
                         (28.8448914, 1.9235816, 12.908253 + 28.8448914))
        self.assertEqual((rows[2]["conjecturer"], rows[2]["ce_filter"], rows[2]["total"]), (None, 1.4685178, 67.822869))

    def test_the_stage_measure_leaves_out_the_intermittent_compression(self):
        # Why the two numbers differ: native.prover plus the intermittent compression is the log's
        # Runtime prover, to within the bookkeeping between the two clocks (under a millisecond).
        for tag, runtime_prover in zip(BATCHES, (8.75266, 46.0669, 61.0531)):
            stages = {r["stage"]: r["seconds"] for r in RECORDS if r["batch"] == tag}
            with self.subTest(tag=tag):
                combined = stages["native.prover"] + stages.get("native.compressor.intermittent", 0.0)
                self.assertAlmostEqual(combined, runtime_prover, delta=0.001)

    def test_a_run_that_ended_in_its_second_batch_reports_the_first(self):
        # The run stopped while FTA1 ran: its log ends there, and its stage file holds Peano's
        # records and FTA1's conjecturer only.
        log = LOG.split("Runtime batch preparation: 0.83592")[0]
        timing = "\n".join(json.dumps(r) for r in RECORDS
                           if r["batch"] == "Peano" or r["stage"] == "native.conjecturer")
        rows = report.run_report(log, timing, BATCHES, "main")["batches"]
        seen = [(row["theorems"], row["prover"]) for row in rows]
        self.assertEqual(seen, [(178, 8.75266), (None, None), (None, None)], f"the page's rows say {seen}")

    def test_a_prover_time_in_exponent_form_is_read_whole(self):
        log = "Runtime prover: 8.1e-05 seconds\nNumber proven theorems: 0\n"
        prover = report.run_report(log, "", ["A"], "main")["batches"][0]["prover"]
        self.assertEqual(prover, 8.1e-05, f"the page's prover seconds are {prover}")


if __name__ == "__main__":
    unittest.main()

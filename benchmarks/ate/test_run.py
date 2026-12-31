"""Offline checks for the paired ATE-Bench measurements."""

import json
from pathlib import Path
import tempfile
import unittest

import run


def usage(inputs, outputs):
    return json.dumps(
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": inputs,
                        "cached_input_tokens": inputs // 2,
                        "output_tokens": outputs,
                        "reasoning_output_tokens": outputs // 2,
                    }
                },
            },
        }
    )


class Metrics(unittest.TestCase):
    context = json.dumps(
        {
            "type": "turn_context",
            "payload": {"model": run.MODEL, "effort": run.EFFORT},
        }
    )

    def test_one_agent_prompt_can_require_multiple_model_calls(self):
        records = [self.context, usage(100, 20), usage(100, 20), usage(240, 50)]
        self.assertEqual(
            run.telemetry(records),
            dict(calls=2, mean_input=120, input=240, output=50),
        )

    def test_do_not_merge_resets_or_model_switches(self):
        for delta in (usage(90, 21), self.context.replace(run.MODEL, "another")):
            with self.assertRaises(ValueError):
                run.telemetry([self.context, usage(100, 20), delta])

    def test_inspect_referenced_lines_only_inside_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "rill"
            source.mkdir()
            (source / "core.blood").write_text("namespace app\n// layer\n")
            (root / "private.py").write_text("secret\n")
            good = "<final_answer>See rill/core.blood:1-2</final_answer>"
            self.assertEqual(
                run.citations(good, source),
                dict(tagged=True, citations=1, unresolved=0),
            )
            (source / "rill").mkdir()
            (source / "rill" / "model.blood").write_text("namespace app\n")
            cites = "rill/model.blood:1 rill/rill/model.blood:1"
            self.assertEqual(run.citations(cites, source)["unresolved"], 0)
            bad = "../private.py:1 [a](core.blood#L3) core.blood:2-9"
            self.assertEqual(
                run.citations(bad, source),
                dict(tagged=False, citations=3, unresolved=3),
            )

    def test_interrupted_attempt_is_not_silently_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            answer = root / "answer.txt"
            answer.write_text("partial")
            for _ in range(2):
                self.assertEqual(
                    run.attempt(root, None, None, "", 10)["status"], "interrupted"
                )
                self.assertEqual(answer.read_text(), "partial")

    def test_measure_the_median_of_task_reductions_without_pooling_calls(self):
        rows = []
        for task, pith, rill in (("A", 2, 1), ("B", 10, 7), ("C", 60, 90)):
            for arm, n in (("pith-train", pith), ("rill", rill)):
                rows.append(
                    dict(
                        task=task,
                        framework=arm,
                        round=1,
                        status="finished",
                        mechanical=False,
                        **dict.fromkeys(run.METRICS, n),
                    )
                )
        result = run.paired_effort(rows, ["A", "B", "C"], 1)
        self.assertAlmostEqual(result["calls"]["median_reduction_percent"], 30.0)
        with self.assertRaises(ValueError):
            run.paired_effort(rows[:-1] + [rows[0]], ["A", "B", "C"], 1)
        rows[-1]["status"] = "timeout"
        self.assertIsNone(run.paired_effort(rows, ["A", "B", "C"], 1))

    def test_timeout_is_counted_and_prevents_a_favorable_median(self):
        base = dict(task="Q7", framework="rill", status="finished", mechanical=True)
        rows = [base | dict.fromkeys(run.METRICS, n) for n in (9, 1, 4)]
        self.assertEqual(run.summarize(rows)["Q7"]["rill"]["median"]["calls"], 4)
        rows[1].update(status="timeout", mechanical=False)
        self.assertEqual(
            run.summarize(rows)["Q7"]["rill"], dict(attempts=3, mechanical=2)
        )


if __name__ == "__main__":
    unittest.main()

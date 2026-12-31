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
            source = root / "hemax"
            source.mkdir()
            (source / "core.blood").write_text("namespace app\n// layer\n")
            (root / "private.py").write_text("secret\n")
            good = "<final_answer>See hemax/core.blood:1-2</final_answer>"
            self.assertEqual(
                run.citations(good, source),
                dict(tagged=True, citations=1, unresolved=0),
            )
            (source / "hemax").mkdir()
            (source / "hemax" / "model.blood").write_text("namespace app\n")
            cites = "hemax/model.blood:1 hemax/hemax/model.blood:1"
            self.assertEqual(run.citations(cites, source)["unresolved"], 0)
            bad = "../private.py:1 [a](core.blood#L3) core.blood:2-9"
            self.assertEqual(
                run.citations(bad, source),
                dict(tagged=False, citations=3, unresolved=3),
            )

    def test_displayed_filename_is_scoped_to_its_link(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            for owner in ("left", "right"):
                (source / owner).mkdir()
                (source / owner / "item.py").write_text("one\ntwo\nthree\n")
            for destination in (
                "left/item.py#L1-L3",
                (source / "right/item.py").as_uri() + ":2",
            ):
                linked = f"[item.py:2]({destination})"
                self.assertEqual(
                    run.citations(f"<final_answer>{linked}</final_answer>", source)[
                        "unresolved"
                    ],
                    0,
                )
                # The explicit link doesn't authorize a bare basename elsewhere.
                mixed = f"<final_answer>{linked} item.py:2</final_answer>"
                self.assertEqual(run.citations(mixed, source)["unresolved"], 1)

    def test_explicit_link_must_agree_even_if_another_source_covers_the_label(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            (source / "pkg").mkdir()
            for name in ("item.py", "other.py"):
                (source / "pkg" / name).write_text("one\ntwo\nthree\n")
            for target in (
                "pkg/other.py:2",
                "pkg/item.py:1",
                "pkg/item.py",
                "item.py:2",
                "https://example.org/item.py:2",
                "pkg/other.py:2 'unrelated'",
                "../outside.py:2",
            ):
                with self.subTest(target=target):
                    answer = f"<final_answer>pkg/item.py:1-3 [item.py:2]({target})</final_answer>"
                    self.assertGreater(run.citations(answer, source)["unresolved"], 0)

    def test_plain_shortcuts_need_an_explicit_anchor_and_a_unique_path(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            (source / "pkg" / "lib").mkdir(parents=True)
            (source / "pkg/lib/item.py").write_text("one\ntwo\nthree\n")
            anchor = "pkg/lib/item.py:1-3"
            body = f"<final_answer>item.py:2 {anchor} lib/item.py:2-3</final_answer>"
            self.assertEqual(run.citations(body, source)["unresolved"], 0)
            for answer in (
                "<final_answer>item.py:2</final_answer>",
                "<final_answer>item.py:2-3 pkg/lib/item.py:1-2</final_answer>",
                f"{anchor} <final_answer>item.py:2</final_answer>",
                f"<final_answer>./item.py:2 {anchor}</final_answer>",
                f"<final_answer>../item.py:2 {anchor}</final_answer>",
                f"<final_answer>item.py:2-1 {anchor}</final_answer>",
                f"<final_answer>item.py:0 {anchor}</final_answer>",
                f"<final_answer>missing.py:1 {anchor}</final_answer>",
                f"<final_answer>item.py:3</final_answer> <final_answer>{anchor}</final_answer>",
                f"<final_answer>item.py:2 {anchor}</final_answer> item.py:2",
            ):
                with self.subTest(answer=answer):
                    self.assertGreater(run.citations(answer, source)["unresolved"], 0)
            # A second shorter file still makes the basename ambiguous.
            (source / "alt").mkdir()
            (source / "alt/item.py").write_text("one\n")
            self.assertEqual(run.citations(body, source)["unresolved"], 1)
            # A real root path with a bad range also cannot become a shortcut.
            (source / "lib").mkdir()
            (source / "lib/item.py").write_text("one\n")
            self.assertEqual(run.citations(body, source)["unresolved"], 2)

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
        for task, pith, hemax in (("A", 2, 1), ("B", 10, 7), ("C", 60, 90)):
            for arm, n in (("pith-train", pith), ("hemax", hemax)):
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
        base = dict(task="Q7", framework="hemax", status="finished", mechanical=True)
        rows = [base | dict.fromkeys(run.METRICS, n) for n in (9, 1, 4)]
        self.assertEqual(run.summarize(rows)["Q7"]["hemax"]["median"]["calls"], 4)
        rows[1].update(status="timeout", mechanical=False)
        self.assertEqual(
            run.summarize(rows)["Q7"]["hemax"], dict(attempts=3, mechanical=2)
        )

    def test_check_hemax_revision_accepts_train_and_legacy_rill_trees(self):
        repo = Path(__file__).resolve().parents[2]
        run.check_hemax_revision(repo, "HEAD")
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run.git(tmp, "init", "-q")
            for tree in ("rill", "train"):
                (tmp / tree).mkdir()
                (tmp / tree / "package.blood").write_text("Package {}\n")
                run.git(tmp, "add", ".")
                run.git(
                    tmp,
                    "-c",
                    "user.email=test@local",
                    "-c",
                    "user.name=test",
                    "commit",
                    "-qm",
                    tree,
                )
                rev = run.git(tmp, "rev-parse", "HEAD").decode().strip()
                run.check_hemax_revision(tmp, rev)
            with self.assertRaises(ValueError):
                run.check_hemax_revision(tmp, "0000000000000000000000000000000000000000")


if __name__ == "__main__":
    unittest.main()

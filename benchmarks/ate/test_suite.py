"""Offline protocol checks. No provider calls, model downloads or device access."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import agents
import report
import suite


class ThreeArmTrial(unittest.TestCase):
    def test_resume_stops_before_next_session_after_a_denial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(root=root, limit=0)
            jobs = list(suite.order(["Q1"], ["codex"], 1))
            saved = root / jobs[0]["id"] / "stats.json"
            saved.parent.mkdir(parents=True)
            for row in (
                {"status": "permission_blocked"},
                {"status": "unmeasured", "denial_notices": 1},
            ):
                saved.write_text(json.dumps(row))
                with self.assertRaisesRegex(PermissionError, jobs[0]["id"]):
                    suite.run_schedule(args, {}, {}, jobs)
                self.assertFalse((root / jobs[1]["id"]).exists())
                self.assertEqual(json.loads(saved.read_text()), row)

    def test_order_balances_every_task_and_agent_over_three_rounds(self):
        agents = ["claude", "codex"]
        jobs = list(suite.order(suite.TASKS, agents, 3))
        self.assertEqual(len({row["id"] for row in jobs}), 360)
        for task in suite.TASKS:
            for agent in agents:
                for arm in suite.ARMS:
                    ranks = sorted(
                        j["order"]
                        for j in jobs
                        if j["task"] == task and j["agent"] == agent and j["arm"] == arm
                    )
                    self.assertEqual(ranks, [1, 2, 3])

    def test_partial_attempts_survive_resumption_and_do_not_get_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(
                tasks={"Q5": dict(group=suite.QA)}, agents={"codex": {}}, rounds=1
            )
            entry = next(suite.order(plan["tasks"], plan["agents"], 1))
            folder = root / entry["id"]
            folder.mkdir(parents=True)
            (folder / "answer.txt").write_text("unfinished")
            args = type("Args", (), {"root": root})()
            suite.attempt(args, plan, entry, {})
            rows = report.collect(root, plan, {})
            self.assertEqual(
                [r["status"] for r in rows], ["interrupted", "missing", "missing"]
            )
            self.assertEqual(rows[0]["verdict"], "reject")
            self.assertEqual((folder / "answer.txt").read_text(), "unfinished")

    def test_split_citation_review_and_language_adaptation(self):
        votes = [
            dict(reviewer="a", verdict="literal", citations="confirmed"),
            dict(reviewer="b", verdict="reject", citations="wrong line"),
        ]
        self.assertEqual(report.verdict(suite.QA, votes), "pending")
        votes.append(dict(reviewer="c", verdict="reject", citations="missing symbol"))
        self.assertEqual(report.verdict(suite.QA, votes), "reject")
        with self.assertRaises(ValueError):
            report.verdict(suite.QA, votes[:1] * 2)
        evidence = dict(
            verdict="adapted", artifact="loss", adaptation="different language"
        )
        reviewers = [dict(evidence, reviewer=name) for name in ("a", "b")]
        self.assertEqual(report.verdict(suite.OPS, reviewers), "adapted")
        with self.assertRaises(ValueError):
            report.verdict(suite.FEATURE, reviewers)

    def test_failed_attempt_is_charged_and_lower_success_blocks_a_gain(self):
        results = [
            dict(verdict="literal", calls=n, input=100, mean_input=20, output=10)
            for n in (5, 7, 8)
        ]
        base = report.summarize(results, suite.QA, False)
        results[0].update(verdict="reject", calls=20)
        results[1].update(verdict="adapted", calls=2)
        results[2].update(calls=2)
        arm = report.summarize(results, suite.QA, False)
        self.assertEqual(arm["observed_cost"]["calls"], 24)
        self.assertEqual(arm["median"]["calls"], 2)
        self.assertEqual(arm["accepted"], 1)
        self.assertNotIn("seconds", arm["median"])
        self.assertEqual(report.summarize(results, suite.QA, True)["accepted"], 2)
        result = report.compare(
            suite.QA, {"Q1": {"hemax": arm, "current": base}}, "current", 3
        )
        self.assertIn("Q1 lower success rate", result["holds"])

    def test_zero_baselines_and_regressions_stay_visible(self):
        row = dict(
            verdict="literal",
            calls=20,
            input=100,
            mean_input=5,
            output=40,
            seconds=30,
            gpu_seconds=0,
        )
        base = report.summarize([row], suite.OPS, False)
        edit = report.summarize(
            [row | dict(calls=16, seconds=36, gpu_seconds=10)], suite.OPS, False
        )
        result = report.compare(
            suite.OPS, {"O1": {"hemax": edit, "pinned": base}}, "pinned", 3
        )
        self.assertEqual(result["by_task"]["O1"]["gpu_seconds"], dict(difference=10))
        self.assertIn("O1 investigate seconds regression", result["holds"])
        self.assertIn("repeat close calls result", result["holds"])

    def test_completed_claude_messages_count_cache_tokens_and_merge_repeated_blocks(
        self,
    ):
        def block(identity, output):
            usage = dict(
                input_tokens=7,
                cache_creation_input_tokens=4,
                cache_read_input_tokens=2,
                output_tokens=output,
            )
            return dict(
                type="assistant", message=dict(model="model", id=identity, usage=usage)
            )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events"
            events = [
                block("a", 1),
                block("a", 4),
                block("b", 3),
                dict(type="result", subtype="success", result="answer"),
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in events))
            self.assertEqual(
                agents.claude_metrics(path, "model"),
                dict(calls=2, input=26, output=7, mean_input=13, completed=True),
            )
            with self.assertRaises(ValueError):
                agents.claude_metrics(path, "changed")

    def test_non_agent_timeout_returns_the_failed_session_duration(self):
        with subprocess.Popen(
            [sys.executable, "-c", "import time;time.sleep(15)"], start_new_session=True
        ) as proc:
            record = agents.run_session(proc, 0.01, None, False)
        self.assertEqual(record["status"], "timeout")
        self.assertGreater(record["seconds"], 0)
        self.assertNotEqual(record["exit_code"], 0)

    def test_antigravity_uses_model_steps_and_reconciles_automatic_overhead(self):
        def completed(idx, kind, x, y, cached):
            usage = dict(input_tokens=x, output_tokens=y, cache_read_tokens=cached)
            return dict(
                event="step_update",
                step_update=dict(
                    step_index=idx, step_type=kind, state="DONE", usage=usage
                ),
            )

        stream = [
            dict(event="init", init=dict(model="neon")),
            completed(1, "agent_response", 20, 7, 0),
            dict(event="step_update", step_update=dict(step_type="tool", state="DONE")),
            completed(3, "agent_response", 12, 8, 19),
            completed(4, "checkpoint", 14, 1, 3),
            dict(
                event="result",
                result=dict(
                    response="done",
                    status="SUCCESS",
                    num_turns=1,
                    usage=dict(input_tokens=46, output_tokens=16, cache_read_tokens=22),
                ),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            events = Path(tmp) / "events"
            events.write_text("".join(json.dumps(event) + "\n" for event in stream))
            result = agents.agy_metrics(events, "neon")
            self.assertEqual(result["calls"], 2)
            self.assertEqual(result["input"], 51)
            self.assertEqual(result["output"], 15)
            self.assertEqual(result["auxiliary_input"], 17)
            self.assertEqual(result["auxiliary_output"], 1)
            self.assertEqual((events.parent / "answer.txt").read_text(), "done")
            with self.assertRaises(ValueError):
                agents.agy_metrics(events, "wrong-model")
            stream.pop(1)
            events.write_text("".join(json.dumps(event) + "\n" for event in stream))
            with self.assertRaises(ValueError):
                agents.agy_metrics(events, "neon")

    def test_external_machine_assessment_never_implies_human_review(self):
        decision = [
            dict(
                reviewer="checker-1", verdict="literal", citations="line-by-line check"
            )
        ]
        self.assertEqual(report.verdict(suite.QA, decision), "pending")
        self.assertEqual(report.verdict(suite.QA, decision, machine=True), "literal")
        self.assertEqual(report.verdict(suite.QA, [], machine=True), "pending")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite.write_json(
                root / "manifest.json",
                dict(tasks={"Q5": dict(group=suite.QA)}, agents={"agy": {}}, rounds=1),
            )
            result = report.report(root, {}, machine=True)
            self.assertEqual(result["human_validation"], "unsupported")
            self.assertFalse(result["literal"]["meets_targets"])

    def test_antigravity_file_only_mode_is_never_a_literal_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(
                tasks={"Q5": dict(group=suite.QA)}, agents={"agy": {}}, rounds=1
            )
            entry = next(suite.order(plan["tasks"], plan["agents"], 1))
            folder = root / entry["id"]
            folder.mkdir(parents=True)
            suite.write_json(
                folder / "stats.json",
                entry
                | dict(
                    status="finished",
                    calls=4,
                    mean_input=20,
                    output=15,
                    adaptation="guided native inspection",
                ),
            )
            vote = {
                entry["id"]: [
                    dict(reviewer="checker", verdict="literal", citations="reviewed")
                ]
            }
            rows = report.collect(root, plan, vote, machine=True)
            self.assertEqual(rows[0]["verdict"], "adapted")
            self.assertEqual(report.summarize(rows[:1], suite.QA, False)["accepted"], 0)
            self.assertEqual(report.summarize(rows[:1], suite.QA, True)["accepted"], 1)

    def test_modifying_workspace_is_detected_even_after_permissions_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "source"
            file.write_text("fresh")
            initial = suite.snapshot(root)
            self.assertFalse(file.stat().st_mode & 0o222)
            file.chmod(0o600)
            file.write_text("changed")
            self.assertNotEqual(initial, suite.snapshot(root))
            root.chmod(0o700)

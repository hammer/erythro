"""Check trace accounting against a small schedule with known overlap and gaps."""

import sqlite3
import unittest

from profile_pipeline import analyze


class PipelineTrace(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(
            """
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(11, 'gemm'), (12, 'ncclDevKernel_AllReduce');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, demangledName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 10, 0, 11), (2, 6, 0, 11), (4, 12, 0, 12),
                (9, 14, 1, 11), (20, 30, 2, 11), (21, 29, 3, 12);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, deviceId, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (12, 17, 0, 10, 64), (17, 18, 2, 2, 4);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(16, 17, 1, 128);
            """
        )

    def test_overlapping_ranks_are_counted_once(self):
        report = analyze(self.db, 2, 2)
        self.assertEqual(report["span_ns"], 30)
        rank = report["devices"][0]
        self.assertEqual(rank["work_only_ns"], 4)
        self.assertEqual(rank["overlap_ns"], 6)
        self.assertEqual(rank["communication_only_ns"], 7)
        self.assertEqual(rank["unobserved_ns"], 13)
        self.assertEqual(rank["inclusive_ns"]["non_nccl_kernel"], 10)
        self.assertEqual(rank["counts"]["non_nccl_kernel"], 2)
        self.assertEqual(rank["bytes"]["peer"], 64)
        stage = report["stages"][0]
        self.assertEqual(stage["overlap_ns"], 11)
        self.assertEqual(stage["communication_only_ns"], 2)
        self.assertEqual(report["stages"][1]["unobserved_ns"], 19)
        total = report["all"]
        self.assertEqual(total["work_only_ns"], 6)
        self.assertEqual(total["overlap_ns"], 19)
        self.assertEqual(total["communication_only_ns"], 3)
        self.assertEqual(total["unobserved_ns"], 2)

    def test_rejects_device_with_copies_but_no_kernel(self):
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=2")
        with self.assertRaisesRegex(ValueError, "per-kernel devices"):
            analyze(self.db, 2, 2)

    def test_rejects_graph_capture_and_unresolved_names(self):
        self.db.executescript(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start, end);"
            "INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(0, 4);"
        )
        with self.assertRaisesRegex(ValueError, "graph activity"):
            analyze(self.db, 2, 2)
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        self.db.execute("DELETE FROM StringIds WHERE id=12")
        with self.assertRaisesRegex(ValueError, "unresolved"):
            analyze(self.db, 2, 2)

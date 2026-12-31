"""Decode the C++ PJRT options with the independent XLA implementation in jaxlib."""

import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import unittest

from jaxlib import xla_client
import numpy as np

# Long strings, negative integers and non-contiguous IDs exercise field and
# length varints which the former single-device byte string could not express.
PROBE = r"""
#include "pjrt_options.h"
#include <iostream>

int main(int argc, char** argv) {
  std::vector<int> ids;
  for (int i = 2; i < argc; ++i) ids.push_back(std::stoi(argv[i]));
  auto options = erythro::strict_options(argv[1]);
  if (ids.size() > 1) {
    options.emplace("precision", 0.125);
    options.emplace("bias", std::int64_t{-400});
    options.emplace("description", std::string(256, 'x'));
  }
  try {
    std::cout << erythro::compile_options(ids, ids.size() > 1, options);
  } catch (const std::invalid_argument& e) {
    std::cerr << e.what();
    return 1;
  }
}
"""


class PjrtOptionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.probe = Path(tmp.name) / "options"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17",
                "-I",
                Path(__file__).resolve().parent,
                "-x",
                "c++",
                "-",
                "-o",
                cls.probe,
            ],
            input=PROBE,
            text=True,
            check=True,
        )

    def decode(self, platform, ids):
        data = subprocess.check_output([self.probe, platform, *map(str, ids)])
        options = xla_client.CompileOptions.ParseFromString(data)
        expected = xla_client.DeviceAssignment.create(np.array([ids], dtype=np.int32))
        self.assertEqual(options.device_assignment.serialize(), expected.serialize())
        self.assertEqual(options.num_replicas, 1)
        self.assertEqual(options.num_partitions, len(ids))
        self.assertTrue(options.executable_build_options.use_spmd_partitioning)
        return options

    def test_cpu_strict(self):
        options = self.decode("cpu", [0])
        self.assertFalse(options.executable_build_options.use_shardy_partitioner)
        overrides = dict(options.env_option_overrides)
        self.assertEqual(set(overrides), {"xla_allow_excess_precision"})
        self.assertIs(overrides["xla_allow_excess_precision"], False)

    def test_shardy_preserves_device_order_and_override_types(self):
        options = self.decode("cuda", [129, 3, 0])
        self.assertTrue(options.executable_build_options.use_shardy_partitioner)
        overrides = dict(options.env_option_overrides)
        self.assertIs(overrides["xla_allow_excess_precision"], False)
        self.assertIs(overrides["xla_gpu_deterministic_ops"], True)
        self.assertIs(type(overrides["xla_gpu_autotune_level"]), int)
        self.assertEqual(overrides["xla_gpu_autotune_level"], 0)
        self.assertEqual(overrides["precision"], 0.125)
        self.assertEqual(overrides["bias"], -400)
        self.assertEqual(overrides["description"], "x" * 256)

    def test_reject_duplicate_partition_devices(self):
        result = subprocess.run(
            [self.probe, "cpu", "3", "1", "3"], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("distinct", result.stderr)

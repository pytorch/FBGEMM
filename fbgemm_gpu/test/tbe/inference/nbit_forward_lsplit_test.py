# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import subprocess
import tempfile
import unittest
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

# Set by BUCK; absent in the OSS build, where the test is skipped.
_WORKER: str | None = os.environ.get("NBIT_LSPLIT_WORKER")

_ENV = "FBGEMM_TBE_NOBAG_GPU_ROW_SPLITS"
_NOT_AN_INTEGER = "is not an integer"
_CLAMPED = "is outside [1, 65535]"
_OUTPUT_TAIL_CHARS = 20000
# Each worker pays for a fresh process and CUDA context, so running them one at
# a time exceeds the 600s CI test timeout.
_PARALLEL_WORKERS = 4


@dataclass(frozen=True)
class SplitCase:
    # None leaves the env var unset.
    raw: str | None
    # The grid.y every nobag launch must use on CUDA. ROCm always uses 1.
    expected: int
    # A substring the worker's stderr must contain; None means no warning.
    warning: str | None = None


RESOLVE_CASES: tuple[SplitCase, ...] = (
    SplitCase(None, 1),
    SplitCase("", 1),
    SplitCase("1", 1),
    SplitCase("256", 256),
    SplitCase("65535", 65535),
    SplitCase("65536", 65535, _CLAMPED),
    SplitCase("100000", 65535, _CLAMPED),
    SplitCase("0", 1, _CLAMPED),
    SplitCase("-5", 1, _CLAMPED),
    SplitCase("2147483648", 65535, _CLAMPED),
    SplitCase("99999999999999999999", 65535, _CLAMPED),
    SplitCase("256oops", 1, _NOT_AN_INTEGER),
    SplitCase("abc", 1, _NOT_AN_INTEGER),
    SplitCase(" 256", 1, _NOT_AN_INTEGER),
)

# Compared bitwise against "1".
OUTPUT_CASES: tuple[SplitCase, ...] = (
    SplitCase(None, 1),
    SplitCase("1", 1),
    SplitCase("2", 2),
    SplitCase("16", 16),
    SplitCase("256", 256),
    SplitCase("1024", 1024),
    SplitCase("100000", 65535, _CLAMPED),
)

# The nbit_forward_test.py nobag tests run under each of these.
NOBAG_TEST_CASES: tuple[SplitCase, ...] = (
    SplitCase("2", 2),
    SplitCase("256", 256),
    SplitCase("100000", 65535, _CLAMPED),
)

# 2 one-bag-per-table cases x 3 output dtypes, plus 2 forwards of the cached
# multi-bag case x 3 output dtypes.
NUM_FIXED_OUTPUTS = 12


@dataclass(frozen=True)
class WorkerRun:
    case: SplitCase
    returncode: int
    stdout: str
    stderr: str
    result: dict[str, object] | None


def _launch(case: SplitCase, flags: tuple[str, ...]) -> WorkerRun:
    """Runs the worker in a fresh process with `case.raw` in the
    environment."""
    worker = _WORKER
    assert worker is not None
    env = dict(os.environ)
    env.pop(_ENV, None)
    if case.raw is not None:
        env[_ENV] = case.raw
    with tempfile.TemporaryDirectory() as d:
        out_path = os.path.join(d, "out.pt")
        proc = subprocess.run(
            [worker, out_path, *flags], env=env, capture_output=True, text=True
        )
        result = torch.load(out_path) if proc.returncode == 0 else None
    return WorkerRun(case, proc.returncode, proc.stdout, proc.stderr, result)


@unittest.skipUnless(
    _WORKER is not None,
    "requires the fbcode worker binary via NBIT_LSPLIT_WORKER ($(location)); "
    "not available in the OSS build",
)
@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class NBitForwardLSplitTest(unittest.TestCase):
    def _run(
        self, cases: Iterable[SplitCase], *flags: str
    ) -> dict[str | None, dict[str, object]]:
        """Runs the worker once per case and checks the grid.y each run
        observed and the warning it printed. Returns the results of the runs
        that passed, keyed by `case.raw`."""
        with ThreadPoolExecutor(max_workers=_PARALLEL_WORKERS) as pool:
            runs = list(pool.map(lambda case: _launch(case, flags), cases))
        results: dict[str | None, dict[str, object]] = {}
        for run in runs:
            with self.subTest(raw=run.case.raw):
                results[run.case.raw] = self._check(run)
        return results

    def _check(self, run: WorkerRun) -> dict[str, object]:
        case = run.case
        self.assertEqual(
            run.returncode,
            0,
            f"worker failed with {_ENV}={case.raw!r}:\n"
            f"{run.stdout[-_OUTPUT_TAIL_CHARS:]}\n"
            f"{run.stderr[-_OUTPUT_TAIL_CHARS:]}",
        )
        result = run.result
        assert result is not None

        on_rocm = torch.version.hip is not None
        expected = 1 if on_rocm else case.expected
        grid_y = result["grid_y"]
        assert isinstance(grid_y, dict)
        for family, ys in grid_y.items():
            self.assertTrue(ys, f"no {family} kernel launch in the trace")
            self.assertEqual(
                set(ys), {expected}, f"{family} grid.y with {_ENV}={case.raw!r}"
            )
        if case.warning is not None:
            self.assertIn(case.warning, run.stderr)
        elif not on_rocm:
            self.assertNotIn(f"{_ENV}=", run.stderr)
        return result

    def test_resolved_split(self) -> None:
        """The split each value resolves to, observed as the grid.y of the
        nobag kernel launches, so a value that silently falls back to 1 fails
        even though its output is unchanged."""
        self._run(RESOLVE_CASES)

    def test_l_split_does_not_change_nobag_output(self) -> None:
        """Nobag output is bitwise identical at every split: there is no
        reduction, so nothing can reorder. int16 views keep -0.0 != 0.0; INT4
        output is compared as raw bytes."""
        outputs: dict[str | None, dict[str, torch.Tensor]] = {}
        for raw, result in self._run(OUTPUT_CASES, "--outputs").items():
            case_outputs = result["outputs"]
            assert isinstance(case_outputs, dict)
            outputs[raw] = case_outputs
        self.assertIn("1", outputs, f"the {_ENV}=1 reference run failed")
        base = outputs["1"]
        self.assertEqual(len(base), NUM_FIXED_OUTPUTS)
        for key, ref in base.items():
            with self.subTest(case=key):
                self.assertGreater(ref.numel(), 0, "reference output is empty")
                self.assertGreater(
                    int(ref.abs().max().item()), 0, "reference output is all zero"
                )
                for raw, case_outputs in outputs.items():
                    out = case_outputs[key]
                    self.assertEqual(out.shape, ref.shape, f"{_ENV}={raw!r}: shape")
                    bits = torch.int16 if ref.element_size() == 2 else ref.dtype
                    self.assertTrue(
                        torch.equal(out.view(bits), ref.view(bits)),
                        f"{_ENV}={raw!r} output differs from {_ENV}=1 for {key}",
                    )

    def test_nobag_tests_pass_with_row_splits(self) -> None:
        """The nobag tests in nbit_forward_test.py, each checked against its
        reference implementation, pass with the split in effect."""
        self._run(NOBAG_TEST_CASES, "--nobag-tests")

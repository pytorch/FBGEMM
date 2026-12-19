# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import json
import os
import subprocess
import tempfile
import unittest
from typing import Any, cast, Optional

import torch

# Path to the worker binary, injected via `$(location ...)` in the BUCK env. This
# test relies on a sibling python_binary located through buck, so it only runs in
# the fbcode build; in the OSS (pytest/CMake) build the env var is absent and the
# test is skipped (use .get(), not [], so import never raises during collection).
_WORKER: Optional[str] = os.environ.get("NBIT_THREADING_WORKER")


def _run(
    out_path: str,
    threads: Optional[int],
    tables_per_thread: Optional[int],
    rows_per_thread: Optional[int] = None,
    mode: str = "pooled",
    row_parallelism: Optional[bool] = None,
    bag_parallelism: Optional[bool] = None,
    bags_per_thread: Optional[int] = None,
    output_pool: Optional[bool] = None,
    cross_table_prefetch: Optional[int] = None,
) -> torch.Tensor:
    """Run the worker in a fresh process with the given threading env and load
    its forward output. The thread count is read once (cached) at the first
    kernel call, so each setting needs its own process."""
    worker = _WORKER
    assert worker is not None  # guaranteed by the skipUnless on the test class
    env = dict(os.environ)
    env.pop("FBGEMM_TBE_MAX_NUM_THREADS", None)
    env.pop("FBGEMM_TBE_MIN_TABLES_PER_THREAD", None)
    env.pop("FBGEMM_TBE_MIN_ROWS_PER_THREAD", None)
    env.pop("FBGEMM_NO_JK", None)
    env.pop("FBGEMM_TBE_NOBAG_ROW_PARALLELISM", None)
    env.pop("FBGEMM_TBE_BAG_PARALLELISM", None)
    env.pop("FBGEMM_TBE_MIN_BAGS_PER_THREAD", None)
    env.pop("FBGEMM_TBE_BAG_PARALLELISM_MIN_B", None)
    env.pop("FBGEMM_TBE_CPU_OUTPUT_POOL", None)
    env.pop("FBGEMM_TBE_CPU_OUTPUT_POOL_MIN_KB", None)
    env.pop("FBGEMM_TBE_CROSS_TABLE_PREFETCH", None)
    # Stats collection forces the whole-table path, so it must not leak in from
    # the ambient environment and silently skip the scheduler under test.
    env.pop("FBGEMM_STATS_ENABLE", None)
    if threads is not None:
        env["FBGEMM_TBE_MAX_NUM_THREADS"] = str(threads)
    if tables_per_thread is not None:
        env["FBGEMM_TBE_MIN_TABLES_PER_THREAD"] = str(tables_per_thread)
    if rows_per_thread is not None:
        env["FBGEMM_TBE_MIN_ROWS_PER_THREAD"] = str(rows_per_thread)
    if row_parallelism is not None:
        # TBE_NOBAG_ROW_PARALLELISM resolves through JK in fbcode and through
        # an (absent, hence false) env var in OSS, so left alone it makes
        # coverage depend on live JK state. FBGEMM_NO_JK=1 switches the gate to
        # env-only lookup so the value below is what the worker actually gets;
        # the worker asserts that it took effect.
        env["FBGEMM_NO_JK"] = "1"
        env["FBGEMM_TBE_NOBAG_ROW_PARALLELISM"] = "1" if row_parallelism else "0"
    if bag_parallelism is not None:
        # Plain env var (no JK), read once per process like the thread count.
        env["FBGEMM_TBE_BAG_PARALLELISM"] = "1" if bag_parallelism else "0"
    if bags_per_thread is not None:
        env["FBGEMM_TBE_MIN_BAGS_PER_THREAD"] = str(bags_per_thread)
    if output_pool is not None:
        # Plain env var, read once per process. The test outputs are under the
        # default 1 MiB pooling floor, so lower it to make sure the pooled
        # allocation is what runs (the worker reports block reuse).
        env["FBGEMM_TBE_CPU_OUTPUT_POOL"] = "1" if output_pool else "0"
        env["FBGEMM_TBE_CPU_OUTPUT_POOL_MIN_KB"] = "64"
    if cross_table_prefetch is not None:
        env["FBGEMM_TBE_CROSS_TABLE_PREFETCH"] = str(cross_table_prefetch)
    subprocess.run([worker, out_path, mode], env=env, check=True)
    return torch.load(out_path)


def _paths_ran(out_path: str) -> dict[str, Any]:
    """What the pooled run that wrote `out_path` reported: which paths it took
    ("fill", the up-front output fill, and "flattened"), the hint count of each
    cross-table prefetch pass it ran ("prefetch_hints") and the counts a serial
    run should report ("expected_hints"). Multi-case modes report one such dict
    per case."""
    with open(out_path + ".paths") as f:
        return json.load(f)


def _run_cases(
    out_path: str, mode: str, cross_table_prefetch: Optional[int]
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run a multi-case worker mode serially; return its outputs and reports,
    keyed by case. A case that raised has a report but no output."""
    outputs = _run(
        out_path, None, None, mode=mode, cross_table_prefetch=cross_table_prefetch
    )
    return cast(dict[str, torch.Tensor], outputs), _paths_ran(out_path)


def _raw_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


@unittest.skipUnless(
    _WORKER is not None,
    "requires the fbcode worker binary via NBIT_THREADING_WORKER ($(location)); "
    "not available in the OSS build",
)
class NBitForwardThreadingTest(unittest.TestCase):
    def test_output_pool_reuse_is_bitwise_identical(self) -> None:
        # With FBGEMM_TBE_CPU_OUTPUT_POOL=1, the last NOBAG call in the worker
        # reuses the previous call's (dirty) output block. The result must equal
        # the pool-off run bit for bit, for the INT4 passthrough and FP16 paths.
        with tempfile.TemporaryDirectory() as d:
            for mode in ("nobag_skewed_reuse", "nobag_fp16_reuse"):
                for threads in (None, 4):
                    off_path = os.path.join(d, f"{mode}_{threads}_off.pt")
                    on_path = os.path.join(d, f"{mode}_{threads}_on.pt")
                    off = _run(off_path, threads, None, mode=mode, output_pool=False)
                    on = _run(on_path, threads, None, mode=mode, output_pool=True)
                    self.assertTrue(
                        _paths_ran(on_path)["reused"],
                        f"{mode}/{threads}: pooled run did not reuse its block",
                    )
                    self.assertGreater(int(torch.count_nonzero(off)), 0)
                    self.assertTrue(
                        torch.equal(on, off),
                        f"{mode}/{threads}: pooled output differs from unpooled",
                    )

    def test_threading_does_not_change_result(self) -> None:
        # Each config maps to (FBGEMM_TBE_MAX_NUM_THREADS, FBGEMM_TBE_MIN_TABLES_PER_THREAD).
        # Outputs must be BITWISE identical across all of them: table-threading
        # partitions independent per-table work into disjoint output slices, with
        # no cross-thread reduction, so there is no floating-point reordering.
        configs = {
            "single_thread": (1, None),  # explicit serial
            "default_no_env": (None, None),  # no env var -> serial path
            "2T_guard": (2, None),  # 2 threads, default granularity (G=16)
            "2T_all": (2, 1),  # 2 threads, thread every call
            "4T_all": (4, 1),  # 4 threads, thread every call
        }
        with tempfile.TemporaryDirectory() as d:
            outputs = {
                name: _run(os.path.join(d, f"{name}.pt"), thr, tpt)
                for name, (thr, tpt) in configs.items()
            }
            base = outputs["single_thread"]
            self.assertTrue(torch.isfinite(base).all(), "reference output not finite")
            self.assertGreater(
                int(torch.count_nonzero(base)), 0, "reference output is all zeros"
            )
            for name, out in outputs.items():
                self.assertEqual(out.shape, base.shape, f"{name}: shape mismatch")
                self.assertTrue(
                    torch.equal(out, base),
                    f"{name} output differs from single_thread (threading changed the result)",
                )

    def _assert_same_bits(
        self, out: torch.Tensor, base: torch.Tensor, what: str
    ) -> None:
        # Raw bytes, not torch.equal: that treats -0.0 as equal to 0.0.
        self.assertEqual(out.shape, base.shape, f"{what}: shape")
        self.assertEqual(out.dtype, base.dtype, f"{what}: dtype")
        self.assertTrue(
            torch.equal(_raw_bytes(out), _raw_bytes(base)), f"{what}: bits differ"
        )

    def test_cross_table_prefetch_does_not_change_result(self) -> None:
        # Cross-table prefetch only issues prefetches, so every arm must match
        # the default bit for bit. The request-only workload is the shape it
        # targets: 511 features of mixed width/type, B=1, many empty bags.
        # Config is (CROSS_TABLE_PREFETCH, MAX_NUM_THREADS). Each serial arm
        # with K > 0 must report one pass hinting exactly the ids its window
        # covers. The 4-thread arm runs one table per range, which takes the
        # plain loop, so it must report no pass.
        configs = {
            "prefetch_0": (0, None),
            "prefetch_1": (1, None),
            "prefetch_16": (16, None),
            "prefetch_256": (256, None),
            "prefetch_past_end": (1_000_000, None),
            "prefetch_256_4T": (256, 4),
        }
        with tempfile.TemporaryDirectory() as d:
            for mode in (
                "pooled_request_only",
                "pooled_request_only_weighted",
                "pooled_request_only_b3_int64_fp32",
            ):
                base_path = os.path.join(d, f"{mode}_default.pt")
                base = _run(base_path, None, None, mode=mode)
                self.assertTrue(
                    torch.isfinite(base).all(), "reference output not finite"
                )
                self.assertGreater(int(torch.count_nonzero(base)), 0)
                self.assertGreater(int((base == 0).sum()), 0, "no empty bags")
                self.assertEqual(
                    _paths_ran(base_path)["prefetch_hints"],
                    [],
                    f"{mode}: prefetch ran with the env var unset",
                )
                for name, (rows, threads) in configs.items():
                    path = os.path.join(d, f"{mode}_{name}.pt")
                    out = _run(
                        path,
                        threads,
                        1 if threads else None,
                        mode=mode,
                        cross_table_prefetch=rows,
                    )
                    self._assert_same_bits(out, base, f"{mode}/{name}")
                    report = _paths_ran(path)
                    if rows == 0:
                        self.assertEqual(report["expected_hints"], [])
                    else:
                        self.assertGreater(
                            report["expected_hints"][0],
                            0,
                            f"{mode}/{name}: nothing to prefetch",
                        )
                    self.assertEqual(
                        report["prefetch_hints"],
                        [] if threads else report["expected_hints"],
                        f"{mode}/{name}: prefetch hints",
                    )

    def test_cross_table_prefetch_covers_weight_types_and_layouts(self) -> None:
        # The other pooled dispatches and layouts (see _prefetch_layouts in the
        # worker): every weight type weighted and not, pruning, tables in both
        # weights buffers, the INT4 GPU-rounding op, one table (no pass) and
        # no indices (a pass that hints nothing). With K > 0 every case must
        # keep the default's bits and hint exactly the rows a pass should.
        # Every run must report and output all of these cases, so a case that
        # one run drops cannot go unchecked.
        cases = [
            "int4_gpu_rounding",
            "no_indices",
            "placements",
            "pruned",
            "single_table",
            "weight_types",
            "weight_types_weighted",
        ]
        with tempfile.TemporaryDirectory() as d:
            base, base_reports = _run_cases(
                os.path.join(d, "default.pt"), "prefetch_layouts", None
            )
            self.assertEqual(sorted(base_reports), cases, "default")
            self.assertEqual(sorted(base), cases, "default")
            for case, report in base_reports.items():
                self.assertEqual(report["prefetch_hints"], [], case)
                if case != "no_indices":
                    self.assertGreater(int(torch.count_nonzero(base[case])), 0, case)
            for rows in (1, 256):
                outputs, reports = _run_cases(
                    os.path.join(d, f"k{rows}.pt"), "prefetch_layouts", rows
                )
                self.assertEqual(sorted(reports), cases, f"K={rows}")
                self.assertEqual(sorted(outputs), cases, f"K={rows}")
                for case, report in reports.items():
                    what = f"{case}/K={rows}"
                    self._assert_same_bits(outputs[case], base[case], what)
                    self.assertEqual(
                        report["prefetch_hints"], report["expected_hints"], what
                    )
                    if case not in ("single_table", "no_indices"):
                        self.assertGreater(report["expected_hints"][0], 0, what)

    def test_cross_table_prefetch_bounds_regressions(self) -> None:
        # Malformed and out-of-range input, a DEVICE table 0 and tensors whose
        # storage is shorter than their shape (see _prefetch_bounds in the
        # worker), int32 and int64. With K > 0 the op must raise an error whose
        # first line is the one it raises with K = 0, so later tables cannot
        # preempt an earlier table's error. Where it does not raise, it must
        # keep the bits and hint only real rows.
        with tempfile.TemporaryDirectory() as d:
            base, base_reports = _run_cases(
                os.path.join(d, "k0.pt"), "prefetch_bounds", 0
            )
            for case, report in base_reports.items():
                self.assertEqual(
                    report["error"] is not None, report["expect_error"], case
                )
            for rows in (1, 256):
                outputs, reports = _run_cases(
                    os.path.join(d, f"k{rows}.pt"), "prefetch_bounds", rows
                )
                self.assertEqual(sorted(reports), sorted(base_reports))
                for case, report in reports.items():
                    what = f"{case}/K={rows}"
                    self.assertEqual(report["error"], base_reports[case]["error"], what)
                    if report["error"] is None:
                        self._assert_same_bits(outputs[case], base[case], what)
                        self.assertEqual(
                            report["prefetch_hints"], report["expected_hints"], what
                        )

    def test_cross_table_prefetch_skips_flattened_bags(self) -> None:
        # With bag parallelism on, a lookup that takes the flattened path runs
        # no prefetch pass; one that falls back to the serial loop runs one.
        # Config is (MAX_NUM_THREADS, MIN_BAGS_PER_THREAD, expects flattened).
        configs = {
            "flattened_4T": (4, 1, True),
            "flattened_8T_fine": (8, 8, True),
            "serial_below_onset": (8, 10_000_000, False),
        }
        with tempfile.TemporaryDirectory() as d:
            base = _run(os.path.join(d, "base.pt"), 1, None, mode="pooled_bags")
            for name, (threads, bags_per_thread, flattened) in configs.items():
                path = os.path.join(d, f"{name}.pt")
                out = _run(
                    path,
                    threads,
                    None,
                    mode="pooled_bags",
                    bag_parallelism=True,
                    bags_per_thread=bags_per_thread,
                    cross_table_prefetch=256,
                )
                self._assert_same_bits(out, base, name)
                report = _paths_ran(path)
                self.assertEqual(report["flattened"], flattened, name)
                self.assertGreater(report["expected_hints"][0], 0, name)
                self.assertEqual(
                    report["prefetch_hints"],
                    [] if flattened else report["expected_hints"],
                    name,
                )

    def _assert_bag_chunking_is_bitwise_identical(
        self, mode: str, flattened: bool = True, fill: bool = False
    ) -> None:
        # The POOLED path splits a table's BAG RANGE across threads and draws
        # (table, bag-range) pairs from one flat work list, so tables and bags
        # are balanced by a single dynamic schedule instead of a nested region
        # per table. The pooled_bags workloads have only 4 tables against 1023
        # bags, so table parallelism alone cannot use more than 4 threads and
        # the higher-thread arms are genuinely exercising the bag chunker.
        #
        # Every path gives the same bits, so each arm also asserts which path
        # ran (profiler marker). `flattened=False` (B=1): no arm may take it.
        # `fill`: whether every arm must run the up-front fill (no arm may
        # otherwise).
        #
        # Outputs must be BITWISE identical. A bag is never split -- its whole
        # pooling reduction happens inside one kernel call -- and chunks write
        # disjoint output rows, so no partial sums cross threads and there is no
        # floating-point reordering however the bags are partitioned.
        #
        # Config is (MAX_NUM_THREADS, MIN_BAGS_PER_THREAD, BAG_PARALLELISM,
        # expects flattened). `gate_off_8T` is the old whole-table path.
        configs = {
            "single_thread": (1, None, True, False),
            "default_no_env": (None, None, True, False),  # serial: cap is 1
            "gate_off_8T": (8, None, False, False),
            "2T_bags": (2, 1, True, True),
            "4T_bags": (4, 1, True, True),
            "8T_bags": (8, 1, True, True),
            # Grain small enough to split each table many ways.
            "8T_fine": (8, 8, True, True),
            # Bags-per-thread above the total bag count -> serial fallback even
            # though a thread cap is set.
            "8T_below_onset": (8, 10_000_000, True, False),
        }
        with tempfile.TemporaryDirectory() as d:
            outputs = {
                name: _run(
                    os.path.join(d, f"{mode}_{name}.pt"),
                    thr,
                    None,
                    mode=mode,
                    bag_parallelism=gate,
                    bags_per_thread=bpt,
                )
                for name, (thr, bpt, gate, _) in configs.items()
            }
            for name, (_, _, _, flat) in configs.items():
                paths = _paths_ran(os.path.join(d, f"{mode}_{name}.pt"))
                self.assertEqual(
                    (paths["fill"], paths["flattened"]),
                    (fill, flat and flattened),
                    f"{mode}/{name}: unexpected path",
                )
            base = outputs["single_thread"]
            self.assertGreater(base.numel(), 0, f"{mode}: reference output is empty")
            self.assertGreater(
                int(torch.count_nonzero(base)),
                0,
                f"{mode}: reference output is all zeros",
            )
            self.assertTrue(
                torch.isfinite(base).all(), f"{mode}: reference output not finite"
            )
            for name, out in outputs.items():
                self.assertEqual(
                    out.shape, base.shape, f"{mode}/{name}: shape mismatch"
                )
                self.assertTrue(
                    torch.equal(out, base),
                    f"{mode}/{name} output differs from single_thread "
                    "(bag chunking changed the result)",
                )

    def test_bag_chunking_does_not_change_result(self) -> None:
        self._assert_bag_chunking_is_bitwise_identical("pooled_bags")

    def test_bag_chunking_mean_pooling_does_not_change_result(self) -> None:
        # MEAN normalises by each bag's own length, so a chunk given the wrong
        # bag count divides by the wrong divisor rather than just misplacing a row.
        self._assert_bag_chunking_is_bitwise_identical("pooled_bags_mean")

    def test_bag_chunking_weighted_does_not_change_result(self) -> None:
        # Per-sample weights are read from each chunk's rebased offset, so a
        # wrong offset multiplies the right rows by the wrong weights.
        self._assert_bag_chunking_is_bitwise_identical("pooled_bags_weighted")

    def test_bag_parallelism_b1_does_not_change_result(self) -> None:
        # B=1 is below FBGEMM_TBE_BAG_PARALLELISM_MIN_B (default 2), so with
        # bag parallelism on these lookups run serially rather than falling
        # back to table threading; every arm must still match serial.
        self._assert_bag_chunking_is_bitwise_identical("pooled_b1", flattened=False)

    def test_bag_chunking_padded_total_d_keeps_zero_fill(self) -> None:
        # total_D past D_offsets[T]: every arm must run the up-front fill. The
        # profiler assertion catches a skipped fill, whatever the allocator.
        self._assert_bag_chunking_is_bitwise_identical(
            "pooled_bags_padded_total_d", fill=True
        )

    def test_bag_chunking_int64_offsets_does_not_change_result(self) -> None:
        # int64 indices/offsets hit the other generated kernel instantiation.
        self._assert_bag_chunking_is_bitwise_identical("pooled_bags_int64")

    def test_bag_chunking_fp32_output_does_not_change_result(self) -> None:
        # 4-byte output_t through the flattened path.
        self._assert_bag_chunking_is_bitwise_identical("pooled_bags_fp32")

    def _assert_row_chunking_is_bitwise_identical(self, mode: str) -> None:
        # NOBAG splits a table's ROW RANGE across threads, not just whole
        # tables. The workload is deliberately skewed (one table holds ~85% of
        # the lookups) so table-level parallelism is nearly useless and the
        # chunked scheduler is genuinely exercised.
        #
        # Outputs must still be BITWISE identical: in NOBAG each output row is
        # an independent gather (memcpy of one weight row) writing a disjoint
        # output slice, so there is no cross-thread reduction and no
        # floating-point reordering, regardless of how the rows are partitioned.
        #
        # Config is (MAX_NUM_THREADS, MIN_TABLES_PER_THREAD, MIN_ROWS_PER_THREAD,
        # TBE_NOBAG_ROW_PARALLELISM). The gate is pinned explicitly on every arm
        # so the chunked scheduler is guaranteed to run rather than depending on
        # live JK state; `gate_off_8T` is the old whole-table path, which the
        # chunked arms must match bit for bit.
        configs = {
            "single_thread": (1, None, None, True),
            "default_no_env": (None, None, None, True),  # serial: cap is 1
            "gate_off_8T": (8, 1, None, False),
            "2T_rows": (2, 1, 1, True),
            "4T_rows": (4, 1, 1, True),
            "8T_rows": (8, 1, 1, True),
            # A grain so small that the dominant table is split many ways.
            "8T_fine": (8, 1, 1024, True),
            # Rows-per-thread above the total row count -> falls back to serial
            # even though a thread cap is set.
            "8T_below_onset": (8, 1, 10_000_000, True),
        }
        with tempfile.TemporaryDirectory() as d:
            outputs = {
                name: _run(
                    os.path.join(d, f"{mode}_{name}.pt"),
                    thr,
                    tpt,
                    rpt,
                    mode=mode,
                    row_parallelism=gate,
                )
                for name, (thr, tpt, rpt, gate) in configs.items()
            }
            base = outputs["single_thread"]
            self.assertGreater(base.numel(), 0, f"{mode}: reference output is empty")
            self.assertGreater(
                int(torch.count_nonzero(base)),
                0,
                f"{mode}: reference output is all zeros",
            )
            for name, out in outputs.items():
                self.assertEqual(
                    out.shape, base.shape, f"{mode}/{name}: shape mismatch"
                )
                self.assertTrue(
                    torch.equal(out, base),
                    f"{mode}/{name} output differs from single_thread "
                    "(row chunking changed the result)",
                )

    def test_row_chunking_does_not_change_result(self) -> None:
        # INT4 output: the NOBAG fast path ignores offsets entirely.
        self._assert_row_chunking_is_bitwise_identical("nobag_skewed")

    def test_row_chunking_fp16_output_does_not_change_result(self) -> None:
        # FP16 output consumes the synthesised unit-stride chunk offsets, so
        # this exercises the offset/index/output rebasing the INT4 path skips.
        self._assert_row_chunking_is_bitwise_identical("nobag_fp16")

    def test_row_chunking_int64_offsets_does_not_change_result(self) -> None:
        # int64 indices/offsets hit the other generated kernel instantiation.
        self._assert_row_chunking_is_bitwise_identical("nobag_fp16_int64")


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import contextlib
import functools
import json
import logging
import math
import os
import random
from collections.abc import Callable
from contextlib import nullcontext

import click
import fbgemm_gpu
import numpy as np
import torch
from fbgemm_gpu.bench.bench_utils import benchmark_torch_function
from fbgemm_gpu.utils.torchscript import has_torchscript
from torch.profiler import profile, schedule

logger: logging.Logger = logging.getLogger()
logger.setLevel(logging.DEBUG)

# pyre-fixme[16]: Module `fbgemm_gpu` has no attribute `open_source`.
open_source: bool = getattr(fbgemm_gpu, "open_source", False)

if not open_source:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu/codegen:index_select_ops")


@click.group()
def cli() -> None:
    pass


@cli.command()
@click.option("--batch-size", default=1024)
@click.option("--num-tables", default=100)
@click.option("--min-len", default=1)
@click.option("--max-len", default=200)
@click.option("--use_weights", is_flag=False, show_default=True, default=False)
@click.option("--use_output_length", is_flag=False, show_default=True, default=False)
def permute_2d(
    batch_size: int,
    num_tables: int,
    min_len: int,
    max_len: int,
    use_weights: bool,
    use_output_length: bool,
) -> None:
    lengths = torch.randint(min_len, max_len, size=(num_tables, batch_size))
    permute = list(range(num_tables))
    random.shuffle(permute)
    permute_tensor = torch.IntTensor(permute)

    total_length: int = int(lengths.sum().item())
    indices = torch.randint(0, 99999, size=(total_length,))

    weights = None

    if use_weights:
        weights = torch.rand(size=(total_length,))

    output_length = None

    if use_output_length:
        output_length = total_length

    if torch.cuda.is_available():
        permute_tensor = permute_tensor.cuda()
        lengths = lengths.cuda()
        indices = indices.cuda()
        if weights is not None:
            weights = weights.cuda()

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.permute_2D_sparse_data,
        (permute_tensor, lengths, indices, weights, output_length),
    )

    num_bytes = total_length * indices.element_size()

    if weights is not None:
        num_bytes += total_length * weights.element_size()

    logging.info(f"permute_2D_sparse_data {time} sec {num_bytes / time / 1e9} GB/s")


@cli.command()
@click.option("--world-size", default=128)
@click.option("--num-tables", default=10)
@click.option("--min-len", default=10000)
@click.option("--max-len", default=20000)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="device_trace_{ospid}.json",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run the benchmark on. Default is cuda.",
)
def device(
    world_size: int,
    num_tables: int,
    min_len: int,
    max_len: int,
    export_trace: bool,
    trace_url: str,
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA requested but not available.")

    num_segments = num_tables * world_size
    lengths = torch.randint(min_len, max_len, size=(num_segments,))
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    permute = list(range(num_segments))
    random.shuffle(permute)
    permute_tensor = torch.tensor(permute)
    permuted_length = torch.index_select(lengths, 0, permute_tensor)
    permuted_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(permuted_length)
    jagged_size = offsets[-1]

    if int(jagged_size.item()) > 2**31 - 1:
        raise ValueError(
            f"jagged_size ({int(jagged_size.item())}) exceeds int32 max. "
            "Reduce world_size, num_tables, or length range."
        )

    permute_tensor = permute_tensor.to(device)
    offsets = offsets.to(device)
    permuted_offsets = permuted_offsets.to(device)

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    with context_factory(_kineto_trace_handler):
        time, output = benchmark_torch_function(
            torch.ops.fbgemm.expand_into_jagged_permute,
            (permute_tensor, offsets, permuted_offsets, jagged_size),
        )

    num_bytes = (
        permute_tensor.numel() * permute_tensor.element_size()
        + offsets.numel() * offsets.element_size()
        + permuted_offsets.numel() * permuted_offsets.element_size()
        + output.numel() * output.element_size()
    )
    logging.info(f"expand_into_jagged_permute {time} sec {num_bytes / time / 1e9} GB/s")


@cli.command()
@click.option("--row-size", default=25600)
@click.option("--batch-size", default=4096)
@click.option("--unique-batch-size", default=1024)
@click.option("--input-precision", type=str, default="fp32")
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run benchmark on.",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="batch_reuse_index_select_{phase}_trace_{ospid}.json",
)
def batch_reuse_index_select_device(
    row_size: int,
    batch_size: int,
    unique_batch_size: int,
    input_precision: str,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    # A function for generating indices in batch_reuse
    # pyre-fixme[11]: Annotation `array` is not defined as a type.
    def gen_inverse_index(curr_size: int, final_size: int) -> np.array:
        inverse_index = list(range(curr_size))
        np_arr = np.array(inverse_index)
        for _ in range(final_size - curr_size):
            inverse_index.append(np.random.randint(0, curr_size))
            np_arr = np.array(inverse_index)
            np.random.shuffle(np_arr)
        return np_arr

    dtype = torch.float
    if input_precision == "fp32":
        dtype = torch.float
    elif input_precision == "fp16":
        dtype = torch.half
    else:
        raise RuntimeError(f"Does not support data type {input_precision}")

    # Fixed: use device-aware tensor creation instead of torch.cuda.IntTensor
    # (see tritonbench batch_reuse_index_select operator for the corrected version)
    indices = torch.tensor(
        gen_inverse_index(unique_batch_size, batch_size),
        dtype=torch.int32,
        device=device,
    )

    input = torch.rand(
        unique_batch_size,
        row_size,
        dtype=dtype,
        device=device,
    )
    input.requires_grad = True
    num_bytes = 2 * batch_size * row_size * input.element_size()

    def _kineto_trace_handler(p: profile, phase: str) -> None:
        p.export_chrome_trace(trace_url.format(phase=phase, ospid=os.getpid()))

    def _export_kineto_trace(
        fn: Callable[[], None],
        phase: str,
        num_warmup: int = 2,
        num_active: int = 1,
    ) -> None:
        """Run a separate profiling pass with proper schedule-based tracing.

        The bare ``profile(on_trace_ready=...)`` pattern fails because Kineto's
        default 5-second GPU warmup period expires after the fast benchmark
        finishes, resulting in 0 GPU records.  Using ``schedule()`` with
        explicit ``prof.step()`` calls avoids this entirely.
        """
        if not export_trace:
            return
        total_iters = num_warmup + num_active
        is_cuda = device != "cpu"
        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=num_warmup, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: _kineto_trace_handler(p, phase),
        ) as prof:
            for _ in range(total_iters):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.index_select_dim0, (input, indices, 0, unique_batch_size)
    )
    _export_kineto_trace(
        lambda: torch.ops.fbgemm.index_select_dim0(
            input, indices, 0, unique_batch_size
        ),
        "fwd",
    )
    logging.info(
        f"index_select_dim0 forward: {dtype}, {num_bytes} bytes read/write, {time * 1e3} ms, {num_bytes / time / 1e9} GB/s"
    )

    grad = torch.rand_like(output, dtype=dtype, device=device)
    num_bytes = (input.numel() + output.numel()) * input.element_size()
    time, _ = benchmark_torch_function(
        functools.partial(output.backward, retain_graph=True), (grad,)
    )
    _export_kineto_trace(
        lambda: output.backward(grad, retain_graph=True),
        "bwd",
    )
    logging.info(
        f"index_select_dim0 backward: {dtype}, {num_bytes} bytes read/write, {time * 1e3} ms, {num_bytes / time / 1e9} GB/s"
    )


@cli.command()
@click.option("--max-seq-length", default=500)
@click.option("--batch-size", default=4096)
@click.option("--num-cols", default=256)
@click.option("--num-jagged-tensor-rows", default=4096)
@click.option("--num-zero-padding", default=1024)
@click.option("--index-dtype", type=click.Choice(["int", "long"]), default="int")
@click.option(
    "--jagged-tensor-dtype", type=click.Choice(["float", "half"]), default="float"
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="jagged_index_select_2d_{phase}_trace_{ospid}.json",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run the benchmark on. Default is cuda.",
)
def jagged_index_select_2d_bench(
    max_seq_length: int,
    batch_size: int,
    num_cols: int,
    num_jagged_tensor_rows: int,
    num_zero_padding: int,
    index_dtype: str,
    jagged_tensor_dtype: str,
    export_trace: bool,
    trace_url: str,
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA requested but not available.")

    if num_zero_padding > batch_size:
        raise ValueError(
            f"num_zero_padding ({num_zero_padding}) must be <= batch_size ({batch_size})"
        )

    def jagged_index_select_2d_ref(
        values: torch.Tensor, lengths: torch.Tensor, inverse_lookup: torch.Tensor
    ) -> torch.Tensor:
        offsets = torch.ops.fbgemm.asynchronous_exclusive_cumsum(lengths)
        end_offsets = offsets + lengths
        full_start_offset = torch.index_select(offsets, 0, inverse_lookup)
        full_end_offset = torch.index_select(end_offsets, 0, inverse_lookup)
        index_ranges = torch.stack(
            (full_start_offset, full_end_offset), dim=0
        ).transpose(0, 1)

        to_be_merged_tensors = []
        for row in index_ranges:
            to_be_merged_tensors.append(torch.arange(row[0], row[1], device=device))
        all_indices = torch.cat(to_be_merged_tensors, dim=0)
        new_embeddings = torch.index_select(values, 0, all_indices)
        return new_embeddings

    index_t = {"int": torch.int, "long": torch.long}[index_dtype]
    scalar_t = {"float": torch.float, "half": torch.half}[jagged_tensor_dtype]

    lengths = torch.randint(
        low=0,
        high=max_seq_length,
        size=(num_jagged_tensor_rows,),
        dtype=index_t,
        device=device,
    )

    jagged_size = int(lengths.sum().item())
    values_numel = jagged_size * num_cols
    if values_numel > 2**31 - 1:
        raise ValueError(
            f"values numel ({values_numel}) exceeds int32 max. "
            "The CUDA kernel uses 32-bit indexing. "
            "Reduce num_jagged_tensor_rows, max_seq_length, or num_cols."
        )

    indices, _ = torch.sort(
        torch.randint(
            low=0,
            high=num_jagged_tensor_rows,
            size=(batch_size,),
            dtype=index_t,
            device=device,
        )
    )
    values = torch.rand(
        jagged_size,
        num_cols,
        dtype=scalar_t,
        device=device,
    )
    values.requires_grad = True

    indices[batch_size - num_zero_padding :] = 0

    def _kineto_trace_handler(p: profile, phase: str) -> None:
        p.export_chrome_trace(trace_url.format(phase=phase, ospid=os.getpid()))

    def _export_kineto_trace(
        fn: Callable[[], None],
        phase: str,
        num_warmup: int = 2,
        num_active: int = 1,
    ) -> None:
        """Run a separate profiling pass with proper schedule-based tracing."""
        if not export_trace:
            return
        total_iters = num_warmup + num_active
        is_cuda = device != "cpu"
        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=num_warmup, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: _kineto_trace_handler(p, phase),
        ) as prof:
            for _ in range(total_iters):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()

    time, (output, _) = benchmark_torch_function(
        torch.ops.fbgemm.jagged_index_select,
        (values, lengths, indices),
        num_warmups=10,
        iters=100,
        device=device,
    )
    _export_kineto_trace(
        lambda: torch.ops.fbgemm.jagged_index_select(values, lengths, indices),
        "fwd",
        num_warmup=10,
        num_active=5,
    )

    # Skip the reference implementation when tracing — it has an O(batch_size)
    # Python for-loop that creates thousands of tensors per call, making it
    # extremely slow for large configs.  We only need fbgemm kernel timings.
    time_ref = None
    output_ref = None
    if not export_trace:
        time_ref, output_ref = benchmark_torch_function(
            jagged_index_select_2d_ref,
            (values, lengths, indices),
            num_warmups=10,
            iters=100,
            device=device,
        )

    logging.info(
        "jagged_index_select_2d_bench "
        f"(max_seq_length={max_seq_length}, "
        f"batch_size={batch_size}, "
        f"num_cols={num_cols}, "
        f"num_jagged_tensor_rows={num_jagged_tensor_rows}, "
        f"num_zero_padding={num_zero_padding}, "
        f"index_dtype={index_dtype}, "
        f"jagged_tensor_dtype={jagged_tensor_dtype})"
    )
    ref_str = f", ref {time_ref * 1e3:.3f} ms" if time_ref is not None else ""
    logging.info(f"forward: fbgemm {time * 1e3:.3f} ms{ref_str}")

    grad = torch.rand_like(output)
    time, _ = benchmark_torch_function(
        functools.partial(output.backward, retain_graph=True),
        (grad,),
        num_warmups=10,
        iters=100,
        device=device,
    )
    _export_kineto_trace(
        lambda: output.backward(grad, retain_graph=True),
        "bwd",
        num_warmup=10,
        num_active=5,
    )

    time_ref = None
    if not export_trace and output_ref is not None:
        time_ref, _ = benchmark_torch_function(
            functools.partial(output_ref.backward, retain_graph=True),
            (grad,),
            num_warmups=10,
            iters=100,
            device=device,
        )
    ref_str = f", ref {time_ref * 1e3:.3f} ms" if time_ref is not None else ""
    logging.info(f"backward: fbgemm {time * 1e3:.3f} ms{ref_str}")


def _gen_group_inputs_uniform(
    num_cols: int,
    num_rows: int,
    num_indices: int,
    num_unique_indices: int,
    num_groups: int,
    dtype: torch.dtype,
    sort_indices: bool,
    device: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate homogeneous synthetic inputs for group_index_select_2d_bench.

    Every group shares the same shape: a ``(num_rows, num_cols)`` slice of a
    single ``(num_groups * num_rows, num_cols)`` tensor, with ``num_indices``
    indices drawn from ``num_unique_indices`` distinct rows. Used by
    ``group-index-select-2d-bench`` when ``--input-dims`` is NOT provided.
    """

    def gen_inverse_index(num_unique: int, num_indices: int) -> np.ndarray:
        inverse_index = list(range(num_unique))
        np_arr = np.array(inverse_index)
        for _ in range(num_indices - num_unique):
            inverse_index.append(np.random.randint(0, num_unique))
            np_arr = np.array(inverse_index)
            np.random.shuffle(np_arr)
        return np_arr

    indices_group = []
    for _ in range(num_groups):
        indices = torch.tensor(
            gen_inverse_index(num_unique_indices, num_indices),
            dtype=torch.int32,
            device=device,
        )
        if sort_indices:
            indices, _ = indices.sort()
        indices_group.append(indices)

    input = torch.rand(
        num_groups * num_rows,
        num_cols,
        dtype=dtype,
        device=device,
    )
    input.requires_grad = True
    input_group = list(input.split(num_rows, 0))
    return input_group, indices_group


def _gen_group_inputs_jagged(
    input_dims: str,
    input_strides: str | None,
    num_indices: int,
    dtype: torch.dtype,
    sort_indices: bool,
    device: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate jagged inputs from explicit per-group shapes.

    Each group gets its own ``[num_rows, num_cols]`` tensor (groups may differ
    in both row count and column width) with ``num_indices`` indices each, matching
    real-world / production shapes. Used by ``group-index-select-2d-bench`` when
    ``--input-dims`` is provided; ``--input-strides`` is optional and defaults to
    contiguous strides per group.
    """
    dims = json.loads(input_dims)
    if input_strides is not None and input_strides.strip() != "":
        strides = json.loads(input_strides)
    else:
        strides = [[num_cols, 1] for (_, num_cols) in dims]
    if len(strides) != len(dims):
        raise ValueError(
            f"--input-strides length ({len(strides)}) must match "
            f"--input-dims length ({len(dims)})"
        )

    input_group = []
    for dim, stride in zip(dims, strides):
        t = torch.rand(dim, dtype=dtype, device=device).as_strided(dim, stride)
        t.requires_grad = True
        input_group.append(t)

    indices_group = []
    for dim in dims:
        idx = torch.randint(
            low=0,
            high=dim[0],
            size=(num_indices,),
            dtype=torch.int32,
            device=device,
        )
        if sort_indices:
            idx, _ = idx.sort()
        indices_group.append(idx)

    return input_group, indices_group


@cli.command()
@click.option("--num-cols", type=int, default=None)
@click.option("--num-rows", type=int, default=None)
@click.option("--num-unique-indices", type=int, default=None)
@click.option("--input-precision", type=str, default="fp32")
@click.option("--sort-indices", type=bool, default=True)
@click.option("--num-groups", type=int, default=None)
@click.option(
    "--device",
    type=str,
    default="cuda",
    help="Device to run on (cuda or cpu). Default is cuda.",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="group_index_select_2d_{phase}_trace_{ospid}.json",
)
@click.option(
    "--input-dims",
    type=str,
    default=None,
    help="JSON list of [num_rows, num_cols] per group, e.g. '[[27330,96],[4914,96]]'. "
    "When provided, --num-cols, --num-rows, --num-unique-indices, and --num-groups are ignored.",
)
@click.option(
    "--input-strides",
    type=str,
    default=None,
    help="JSON list of [stride0, stride1] per group. Defaults to contiguous strides if not provided.",
)
@click.option(
    "--num-indices",
    type=int,
    default=None,
    help="Number of indices per group (= output rows / effective batch L).",
)
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=True,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--num-warmups",
    type=int,
    default=50,
    help="Number of warm-up iterations. Excluded from the exported Kineto trace "
    "via the profiler schedule. Raised from 10 to 50 per AMD benchmarking "
    "feedback for more reliable small-config measurements.",
)
@click.option(
    "--iters",
    type=int,
    default=100,
    help="Number of measured iterations recorded in the trace.",
)
def group_index_select_2d_bench(
    num_cols: int | None,
    num_rows: int | None,
    num_unique_indices: int | None,
    input_precision: str,
    sort_indices: bool,
    num_groups: int | None,
    device: str,
    export_trace: bool,
    trace_url: str,
    input_dims: str | None,
    input_strides: str | None,
    num_indices: int | None,
    manual_seed: bool,
    num_warmups: int,
    iters: int,
) -> None:
    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        np.random.seed(42)

    dtype = torch.float
    if input_precision == "fp32":
        dtype = torch.float
    elif input_precision == "fp16":
        dtype = torch.half
    else:
        raise RuntimeError(f"Does not support data type {input_precision}")

    # Two mutually-exclusive shape-specification modes:
    #   uniform (synthetic): --num-groups + --num-rows + --num-cols
    #   jagged  (prod/real): --input-dims + --input-strides
    # --num-indices / --num-unique-indices / --input-precision / --sort-indices
    # apply to both. The uniform scalar flags default to None so we can detect
    # which mode the user selected and reject mixing the two. Checking input_dims
    # directly (rather than via a bool) lets the type checker narrow it.
    if input_dims is not None and input_dims.strip() != "":
        for name, val in [
            ("--num-groups", num_groups),
            ("--num-rows", num_rows),
            ("--num-cols", num_cols),
            ("--num-unique-indices", num_unique_indices),
        ]:
            if val is not None:
                raise ValueError(
                    f"{name} cannot be combined with --input-dims (jagged mode)"
                )
        if num_indices is None:
            raise ValueError(
                "--num-indices is required with --input-dims (jagged mode)"
            )
        input_group, indices_group = _gen_group_inputs_jagged(
            input_dims, input_strides, num_indices, dtype, sort_indices, device
        )
        logging.info(
            f"jagged: {len(input_group)} groups, "
            f"cols={[t.shape[1] for t in input_group]}, "
            f"num_indices={num_indices}, sort_indices={sort_indices}"
        )
    else:
        if input_strides is not None and input_strides.strip() != "":
            raise ValueError("--input-strides requires --input-dims (jagged mode)")
        # Apply uniform-mode effective defaults (preserve today's numbers).
        num_groups = 32 if num_groups is None else num_groups
        num_rows = 4096 if num_rows is None else num_rows
        num_cols = 512 if num_cols is None else num_cols
        num_unique_indices = 1024 if num_unique_indices is None else num_unique_indices
        # Decoupled default: indices count falls back to the row count.
        num_indices = num_rows if num_indices is None else num_indices
        if num_unique_indices > min(num_rows, num_indices):
            raise ValueError(
                f"num_unique_indices ({num_unique_indices}) must be <= "
                f"min(num_rows={num_rows}, num_indices={num_indices})"
            )
        input_group, indices_group = _gen_group_inputs_uniform(
            num_cols,
            num_rows,
            num_indices,
            num_unique_indices,
            num_groups,
            dtype,
            sort_indices,
            device,
        )
        # PyTorch single-tensor reference setup (synthetic/homogeneous path
        # only); kept per reviewer request. Re-enable together with the
        # reference fwd/bwd below to compare torch.index_select vs fbgemm.
        # input = torch.cat(input_group, dim=0)
        # offset_indices = torch.cat(
        #     [idx + num_rows * i for i, idx in enumerate(indices_group)]
        # )
        # num_bytes = 2 * num_rows * num_cols * input.element_size() * num_groups

    bench_kwargs = {"num_warmups": num_warmups, "iters": iters}

    def _kineto_trace_handler(p: profile, phase: str) -> None:
        p.export_chrome_trace(trace_url.format(phase=phase, ospid=os.getpid()))

    def _export_kineto_trace(
        fn: Callable[[], None],
        phase: str,
        num_warmup: int,
        num_active: int,
    ) -> None:
        """Schedule-based profiling pass that records ONLY the measured iters.

        The bare ``profile(on_trace_ready=...)`` pattern records every iteration
        run inside it, warm-ups included -- so the exported trace (and the
        per-kernel stats derived from it) would be polluted by the warm-up
        launches. Using ``schedule(wait=0, warmup=num_warmup, active=num_active)``
        with explicit ``prof.step()`` calls excludes the warm-ups from the trace
        (AMD benchmarking feedback, point 1).
        """
        if not export_trace:
            return
        total_iters = num_warmup + num_active
        is_cuda = device != "cpu"
        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=num_warmup, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: _kineto_trace_handler(p, phase),
        ) as prof:
            for _ in range(total_iters):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()

    # Benchmark forward. When exporting a trace, the schedule-based pass below is
    # the single execution and the canonical source of the reported per-kernel
    # numbers (warm-ups excluded). Otherwise fall back to benchmark_torch_function
    # for a logged scalar. A single forward call is captured first to build the
    # autograd graph consumed by the backward pass.
    output_group = torch.ops.fbgemm.group_index_select_dim0(input_group, indices_group)
    if export_trace:
        _export_kineto_trace(
            lambda: torch.ops.fbgemm.group_index_select_dim0(
                input_group, indices_group
            ),
            "fwd",
            num_warmups,
            iters,
        )
    else:
        time, output_group = benchmark_torch_function(
            torch.ops.fbgemm.group_index_select_dim0,
            (input_group, indices_group),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )
        logging.info(f"forward group_index_select_dim0: {time:.5f} sec")
    # PyTorch single-tensor reference (synthetic/homogeneous path only); kept
    # per reviewer request. Re-enable together with the reference setup in the
    # synthetic branch above to compare against torch.index_select.
    # time_ref, output_ref = benchmark_torch_function(
    #     torch.index_select,
    #     (input, 0, offset_indices),
    #     **bench_kwargs,
    # )
    # logging.info(
    #     f"forward: PyTorch batch {time_ref:.5f} sec ({num_bytes / time_ref / 1e9:.5f} GB/s), "
    #     f"fbgemm group {time:.5f} sec ({num_bytes / time / 1e9:.5f} GB/s)"
    # )

    # Benchmark backward
    # pyre-fixme[6]: For 1st argument expected `Union[list[Tensor],
    #  typing.tuple[Tensor, ...]]` but got `Tensor`.
    cat_output = torch.cat(output_group, dim=1)
    grad = torch.rand_like(cat_output)
    if export_trace:
        _export_kineto_trace(
            lambda: cat_output.backward(grad, retain_graph=True),
            "bwd",
            num_warmups,
            iters,
        )
    else:
        time, _ = benchmark_torch_function(
            functools.partial(cat_output.backward, retain_graph=True),
            (grad,),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )
        logging.info(f"backward group_index_select_dim0: {time:.5f} sec")
    # PyTorch single-tensor reference backward (synthetic/homogeneous path
    # only); kept per reviewer request.
    # grad_ref = torch.rand_like(output_ref)
    # time_ref, _ = benchmark_torch_function(
    #     functools.partial(output_ref.backward, retain_graph=True),
    #     (grad_ref,),
    #     **bench_kwargs,
    # )
    # logging.info(
    #     f"backward: PyTorch batch {time_ref:.5f} sec ({num_bytes / time_ref / 1e9:.5f} GB/s), "
    #     f"fbgemm group {time:.5f} sec ({num_bytes / time / 1e9:.5f} GB/s)"
    # )


@cli.command()
@click.option("--num-vecs", default=2048)
@click.option("--num-entries-per-vec", default=1024)
@click.option("--dtype", type=str, default="long")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="asynchronous_complete_cumsum_2d_trace_{ospid}.json",
)
def asynchronous_complete_cumsum_2d_bench(
    num_vecs: int,
    num_entries_per_vec: int,
    dtype: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    # Reference code from TorchRec https://github.com/pytorch/torchrec/pull/332
    def asynchronous_complete_cumsum_2d_ref(lengths: torch.Tensor) -> torch.Tensor:
        f, b = lengths.shape
        offsets_0 = lengths.new_zeros((f, 1))
        offsets_1 = torch.cumsum(lengths, dim=-1).to(lengths.dtype)
        offsets = torch.cat([offsets_0, offsets_1], dim=-1)
        return offsets

    torchscript_available = has_torchscript()
    if torchscript_available:
        asynchronous_complete_cumsum_2d_ref = torch.jit.script(
            asynchronous_complete_cumsum_2d_ref
        )

    assert dtype == "int" or dtype == "long", "Only int and long are supported"
    index_dtype = torch.int64 if dtype == "long" else torch.int32

    # Input validation — backported from tritonbench implementation.
    # The kernel may use PackedTensorAccessor32 with int32 indexing.
    numel = num_vecs * num_entries_per_vec
    if numel >= 2**31:
        raise ValueError(
            f"Input numel = {num_vecs} * {num_entries_per_vec} = {numel} "
            f"exceeds int32 max ({2**31 - 1}). Reduce num_vecs or num_entries_per_vec."
        )

    # Fix: use dtype= directly instead of .type() to avoid creating a
    # default-dtype intermediate tensor.
    x = torch.randint(
        low=0,
        high=100,
        size=(num_vecs, num_entries_per_vec),
        dtype=index_dtype,
    )
    x = x.cuda()

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    time_ref, _ = benchmark_torch_function(
        asynchronous_complete_cumsum_2d_ref, (x,), num_warmups=100, iters=1000
    )

    with context_factory(_kineto_trace_handler):
        # Reduce iterations when tracing to keep trace files manageable.
        # With 1000 iters, this kernel produces 10GB+ trace files that
        # overwhelm JSON parsers.
        trace_warmups = 10 if export_trace else 100
        trace_iters = 100 if export_trace else 1000
        time, _ = benchmark_torch_function(
            torch.ops.fbgemm.asynchronous_complete_cumsum,
            (x,),
            num_warmups=trace_warmups,
            iters=trace_iters,
        )

    logging.info(
        f"asynchronous_complete_cumsum_2d_bench: input shape {x.shape}, dtype {dtype}"
    )
    logging.info(
        "ref time (%s): %.5f sec",
        "TorchScript" if torchscript_available else "eager",
        time_ref,
    )
    logging.info(f"fbgemm_gpu time: {time:.5f} sec")


@cli.command()
@click.option("--batch-size", default=2, help="Number of requests batched together.")
@click.option("--table-size", default=14, help="Number of features/tables (T).")
@click.option("--num-ads", default=1)
@click.option(
    "--total-indices",
    default=234500,
    help="Total indices per request across all tables.",
)
@click.option(
    "--hot-tables", default=2, help="Number of tables holding --hot-fraction."
)
@click.option(
    "--hot-fraction",
    default=0.992,
    help="Fraction of all indices concentrated in --hot-tables.",
)
@click.option("--dtype", type=click.Choice(["float", "long"]), default="long")
@click.option("--itype", type=click.Choice(["int", "long"]), default="int")
@click.option("--device", type=str, default="cuda")
def reorder_batched_ad_indices_skew_bench(
    batch_size: int,
    table_size: int,
    num_ads: int,
    total_indices: int,
    hot_tables: int,
    hot_fraction: float,
    dtype: str,
    itype: str,
    device: str,
) -> None:
    """Benchmark reorder_batched_ad_indices with production-like length skew.

    Inference KJT projection hits this op with few segments (B*T of order tens)
    whose lengths are extremely unbalanced - a couple of features can hold >99%
    of the indices. The uniform-length benchmark above cannot expose the
    resulting load imbalance, since there the work per segment is identical.
    """
    data_type = torch.int64 if dtype == "long" else torch.float
    data_size = 8 if dtype == "long" else 4
    index_type = torch.int64 if itype == "long" else torch.int32

    assert 0 < hot_tables < table_size
    cold_tables = table_size - hot_tables
    hot_len = int(total_indices * hot_fraction) // hot_tables
    cold_len = max(1, int(total_indices * (1.0 - hot_fraction)) // cold_tables)
    per_table = [hot_len] * hot_tables + [cold_len] * cold_tables

    # cat_ad_lengths is laid out [B][T][num_ads] for the non-broadcast case.
    # Citrine C3: create tensors directly on the selected device.
    cat_ad_lengths = torch.tensor(
        [le for _ in range(batch_size) for le in per_table for _ in range(num_ads)],
        device=device,
    ).int()
    total = int(cat_ad_lengths.sum().item())
    cat_ad_indices = torch.randint(low=0, high=100, size=(total,), device=device).to(
        data_type
    )
    batch_offsets = torch.tensor(
        [num_ads * b for b in range(batch_size + 1)], device=device
    ).int()
    num_ads_in_batch = batch_size * num_ads

    reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
        cat_ad_lengths, batch_offsets, num_ads_in_batch, False
    ).to(device)
    cat_ad_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        .to(index_type)
        .to(device)
    )
    reordered_cat_ad_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(reordered_cat_ad_lengths)
        .to(index_type)
        .to(device)
    )

    args = (
        cat_ad_offsets,
        cat_ad_indices,
        reordered_cat_ad_offsets,
        batch_offsets,
        num_ads_in_batch,
        False,
        total,
    )

    # Correctness against the CPU reference before timing.
    got = torch.ops.fbgemm.reorder_batched_ad_indices(*args)
    expect = torch.ops.fbgemm.reorder_batched_ad_indices(
        *(a.cpu() if isinstance(a, torch.Tensor) else a for a in args)
    )
    torch.testing.assert_close(got.cpu(), expect)

    time, _ = benchmark_torch_function(
        torch.ops.fbgemm.reorder_batched_ad_indices,
        args,
        num_warmups=20,
        iters=200,
    )
    num_bytes = 2 * total * data_size
    logging.info(
        f"segments(B*T)={batch_size * table_size} indices={total} "
        f"len/table hot={hot_len} cold={cold_len} | "
        f"time: {time * 1e6:.2f} us ({num_bytes / time / 1e9:.1f} GB/s)"
    )


@cli.command()
@click.option("--batch-size", default=8192)
@click.option("--table-size", default=20)
@click.option("--length", default=50)
@click.option("--num-ads", default=100)
@click.option("--dtype", type=click.Choice(["float", "long"]), default="long")
@click.option("--itype", type=click.Choice(["int", "long"]), default="int")
@click.option("--broadcast-indices", type=bool, default=True)
@click.option("--device", type=str, default="cpu")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="reorder_batched_ad_indices_trace_{ospid}.json",
)
def reorder_batched_ad_indices_bench(
    batch_size: int,
    table_size: int,
    length: int,
    num_ads: int,
    dtype: str,
    itype: str,
    broadcast_indices: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    assert dtype == "float" or dtype == "long", "Only int and long are supported"
    data_type = torch.int64 if dtype == "long" else torch.float
    data_size = 8 if dtype == "long" else 4

    assert itype == "int" or itype == "long", "Only int and long are supported"
    index_type = torch.int64 if itype == "long" else torch.int32

    # Citrine C3: create index tensors directly on the selected device.
    if broadcast_indices:
        cat_ad_indices = (
            torch.randint(
                low=0, high=100, size=(batch_size * table_size * length,), device=device
            )
            .int()
            .to(data_type)
        )
        cat_ad_lengths = (
            torch.cat(
                [
                    torch.tensor([length for _ in range(table_size)])
                    for _ in range(batch_size)
                ],
                0,
            )
            .int()
            .to(device)
        )
    else:
        cat_ad_indices = (
            torch.randint(
                low=0,
                high=100,
                size=(batch_size * table_size * num_ads * length,),
                device=device,
            )
            .int()
            .to(data_type)
        )
        cat_ad_lengths = (
            torch.cat(
                [
                    torch.tensor([length for _ in range(table_size * num_ads)])
                    for _ in range(batch_size)
                ],
                0,
            )
            .int()
            .to(device)
        )

    # Citrine C3: create offsets directly on the selected device.
    batch_offsets = torch.tensor(
        [num_ads * b for b in range(batch_size + 1)], device=device
    ).int()  # Fixed: removed unconditional .cuda() call
    num_ads_in_batch = batch_size * num_ads
    reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
        cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast_indices
    ).to(device)

    cat_ad_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        .to(index_type)
        .to(device)
    )
    reordered_cat_ad_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(reordered_cat_ad_lengths)
        .to(index_type)
        .to(device)
    )

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    with context_factory(_kineto_trace_handler):
        time, _ = benchmark_torch_function(
            torch.ops.fbgemm.reorder_batched_ad_indices,
            (
                cat_ad_offsets,
                cat_ad_indices,
                reordered_cat_ad_offsets,
                batch_offsets,
                num_ads_in_batch,
                broadcast_indices,
                batch_size * table_size * num_ads * length,
            ),
            num_warmups=100,
            iters=1000,
        )
    num_bytes = batch_size * table_size * (num_ads + 1) * length * data_size
    logging.info(
        f"fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
    )


@cli.command()
@click.option("--batch-size", default=8192)
@click.option("--table-size", default=20)
@click.option("--length", default=50)
@click.option("--num-ads", default=100)
@click.option("--broadcast-indices", type=bool, default=True)
@click.option("--device", type=str, default="cpu")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="reorder_batched_ad_lengths_trace_{ospid}.json",
)
def reorder_batched_ad_lengths_bench(
    batch_size: int,
    table_size: int,
    length: int,
    num_ads: int,
    broadcast_indices: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    # Input validation (backported from tritonbench implementation)
    num_ads_in_batch = batch_size * num_ads
    if num_ads_in_batch >= 2**31 - 1:
        raise ValueError(
            f"num_ads_in_batch = batch_size * num_ads = {batch_size} * {num_ads} "
            f"= {num_ads_in_batch} exceeds int32 max ({2**31 - 1}). "
            "The kernel uses int32 indexing. Reduce batch_size or num_ads."
        )
    if broadcast_indices:
        num_lengths = batch_size * table_size
    else:
        num_lengths = batch_size * table_size * num_ads
    if num_lengths >= 2**31 - 1:
        raise ValueError(
            f"Number of length entries = {num_lengths} exceeds int32 max "
            f"({2**31 - 1}). Reduce batch_size, table_size, or num_ads."
        )
    output_size = batch_size * table_size * num_ads
    if output_size >= 2**31 - 1:
        raise ValueError(
            f"Output size = batch_size * table_size * num_ads = {output_size} "
            f"exceeds int32 max ({2**31 - 1}). Reduce parameters."
        )

    if broadcast_indices:
        cat_ad_lengths = (
            torch.cat(
                [
                    torch.tensor([length for _ in range(table_size)])
                    for _ in range(batch_size)
                ],
                0,
            )
            .int()
            .to(device)
        )
    else:
        cat_ad_lengths = (
            torch.cat(
                [
                    torch.tensor([length for _ in range(table_size * num_ads)])
                    for _ in range(batch_size)
                ],
                0,
            )
            .int()
            .to(device)
        )

    # Fixed: use .to(device) directly instead of .int().cuda().to(device)
    # which unconditionally moved to CUDA before moving to the target device
    # Citrine C3: create offsets directly on the selected device.
    batch_offsets = torch.tensor(
        [num_ads * b for b in range(batch_size + 1)], device=device
    ).int()
    num_ads_in_batch = batch_size * num_ads

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    with context_factory(_kineto_trace_handler):
        time, _ = benchmark_torch_function(
            torch.ops.fbgemm.reorder_batched_ad_lengths,
            (
                cat_ad_lengths,
                batch_offsets,
                num_ads_in_batch,
                broadcast_indices,
            ),
            num_warmups=100,
            iters=1000,
        )
    num_bytes = batch_size * table_size * (num_ads + 1) * length * 4
    logging.info(
        f"fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
    )


@cli.command()
@click.option(
    "--batch-size", default=32
)  # 32 is the representative inference batch size
@click.option("--table-size", default=20)
@click.option("--length", default=512)  # long sequence representative case
@click.option("--num-items", default=100)
@click.option("--dim", default=256)
@click.option("--dtype", type=click.Choice(["half", "float"]), default="half")
@click.option("--itype", type=click.Choice(["int", "long"]), default="int")
@click.option("--device", type=str, default="cpu")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="reorder_batched_sequence_embeddings_trace_{ospid}.json",
)
def reorder_batched_sequence_embeddings_bench(
    batch_size: int,
    table_size: int,
    length: int,
    num_items: int,
    dim: int,
    dtype: str,
    itype: str,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    assert (
        dtype == "float" or dtype == "half"
    ), "Only 32/16bits floating point number are supported"
    data_type = torch.half if dtype == "half" else torch.float

    assert itype == "int" or itype == "long", "Only int and long are supported"
    index_type = torch.int64 if itype == "long" else torch.int32

    # The CUDA kernel uses PackedTensorAccessor32 for the 2D embedding tensor
    # (B*T*A*L, D), so the total numel must fit in int32.
    tensor_numel = batch_size * table_size * num_items * length * dim
    assert tensor_numel < 2**31 - 1, (
        f"B*T*A*L*D = {tensor_numel} exceeds int32 max ({2**31 - 1}). "
        "The CUDA kernel uses PackedTensorAccessor32, which requires "
        f"tensor numel < 2^31. Reduce parameters (currently B={batch_size}, "
        f"T={table_size}, A={num_items}, L={length}, D={dim})."
    )

    # Citrine C3: create embeddings directly on the selected device.
    cat_sequence_embeddings = torch.rand(
        batch_size * table_size * num_items * length,
        dim,
        dtype=data_type,
        device=device,
    )
    cat_sequence_embeddings_lengths = (
        torch.cat(
            [
                torch.tensor([length for _ in range(table_size * num_items)])
                for _ in range(batch_size)
            ],
            0,
        )
        .to(index_type)
        .to(device)
    )

    # Citrine C3: create offsets directly on the selected device.
    batch_offsets = torch.tensor(
        [num_items * b for b in range(batch_size + 1)],
        dtype=index_type if device == "cpu" else torch.int32,
        device=device,
    )
    num_items_in_batch = batch_size * num_items
    reordered_cat_sequence_embeddings_lengths = (
        torch.ops.fbgemm.reorder_batched_ad_lengths(
            cat_sequence_embeddings_lengths,
            batch_offsets,
            num_items_in_batch,
        ).to(device)
    )

    cat_sequence_embeddings_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(cat_sequence_embeddings_lengths)
        .to(index_type)
        .to(device)
    )
    reordered_cat_sequence_embeddings_offsets = (
        torch.ops.fbgemm.asynchronous_complete_cumsum(
            reordered_cat_sequence_embeddings_lengths
        )
        .to(index_type)
        .to(device)
    )

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    with context_factory(_kineto_trace_handler):
        time, _ = benchmark_torch_function(
            torch.ops.fbgemm.reorder_batched_sequence_embeddings,
            (
                cat_sequence_embeddings_offsets,
                cat_sequence_embeddings,
                reordered_cat_sequence_embeddings_offsets,
                batch_offsets,
                num_items_in_batch,
            ),
            num_warmups=100,
            iters=1000,
        )
    num_bytes = (
        batch_size
        * table_size
        * num_items
        * length
        * dim
        * cat_sequence_embeddings.element_size()
    )
    logging.info(
        f"fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
    )


@cli.command()
@click.option("--num-inputs", default=1024)
@click.option("--rows", default=100)
@click.option("--columns", default=128)
@click.option("--num-indices", default=2048)
@click.option("--timeline", is_flag=True, default=False)
def index_select_bench(
    num_inputs: int, rows: int, columns: int, num_indices: int, timeline: bool
) -> None:
    input_rows = [rows] * num_inputs
    input_columns = [columns] * num_inputs
    input_num_indices = [num_indices] * num_inputs
    inputs = [
        torch.rand(
            rows,
            cols,
            dtype=torch.float,
            device=torch.accelerator.current_accelerator(),
        )
        for rows, cols in zip(input_rows, input_columns)
    ]
    for i in range(len(inputs)):
        inputs[i].requires_grad = True
    indices = [
        torch.randint(
            low=0,
            high=rows,
            size=(num,),
            dtype=torch.long,
            device=torch.accelerator.current_accelerator(),
        )
        for num, rows in zip(input_num_indices, input_rows)
    ]

    concat_inputs = torch.concat([input.flatten().clone().detach() for input in inputs])
    concat_inputs.requires_grad = True
    concat_indices = torch.concat(indices)

    gis_inputs = [input.clone().detach() for input in inputs]
    for i in range(len(gis_inputs)):
        gis_inputs[i].requires_grad = True

    # Add optimizer to perform zero grad in order to reset gradients
    # before the accumulation phase
    # Citrine C2: use the multi-tensor optimizer implementation.
    optim_index: torch.optim.Optimizer = torch.optim.SGD(inputs, lr=0.1, foreach=True)
    optim_batch: torch.optim.Optimizer = torch.optim.SGD(
        [concat_inputs], lr=0.1, foreach=True
    )
    optim_group: torch.optim.Optimizer = torch.optim.SGD(
        gis_inputs, lr=0.1, foreach=True
    )

    def index_select_fwd_ref(
        inputs: list[torch.Tensor], indices: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        outputs = []
        for input, index in zip(inputs, indices):
            optim_index.zero_grad()
            outputs.append(torch.index_select(input, 0, index))
        return outputs

    def index_select_bwd_ref(
        outputs: list[torch.Tensor], grads: list[torch.Tensor]
    ) -> None:
        for output, grad in zip(outputs, grads):
            optim_index.zero_grad()
            output.backward(grad, retain_graph=True)

    def batch_index_select_fwd(
        concat_inputs: list[torch.Tensor],
        concat_indices: list[int],
        input_num_indices: list[int],
        input_rows: list[int],
        input_columns: list[int],
    ) -> torch.Tensor:
        optim_batch.zero_grad()
        return torch.ops.fbgemm.batch_index_select_dim0(
            concat_inputs, concat_indices, input_num_indices, input_rows, input_columns
        )

    def group_index_select_fwd(
        gis_inputs: list[torch.Tensor], indices: list[int]
    ) -> torch.Tensor:
        optim_group.zero_grad()
        return torch.ops.fbgemm.group_index_select_dim0(gis_inputs, indices)

    def batch_group_index_select_bwd(
        output: torch.Tensor,
        grads: list[torch.Tensor],
        optim: torch.optim.Optimizer,
    ) -> None:
        optim.zero_grad()
        return output.backward(grads, retain_graph=True)

    bench_kwargs = {"num_warmups": 10, "iters": 10 if timeline else 100}
    profile_ctx = profile if timeline else contextlib.nullcontext

    with profile_ctx() as prof:
        time_pyt, out_pyt = benchmark_torch_function(
            index_select_fwd_ref,
            (inputs, indices),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

        time_bis, out_bis = benchmark_torch_function(
            batch_index_select_fwd,
            (
                concat_inputs,
                concat_indices,
                input_num_indices,
                input_rows,
                input_columns,
            ),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

        time_gis, out_gis = benchmark_torch_function(
            group_index_select_fwd,
            (gis_inputs, indices),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

    if timeline:
        # pyrefly: ignore [missing-attribute]
        prof.export_chrome_trace("index_select_fwd_trace.json")

    grads = [torch.rand_like(out) for out in out_pyt]
    concat_grads = torch.concat([grad.flatten() for grad in grads])
    concat_out_gis = torch.concat([out.flatten() for out in out_gis])

    with profile_ctx() as prof:
        time_bwd_pyt, _ = benchmark_torch_function(
            index_select_bwd_ref,
            (out_pyt, grads),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

        time_bwd_bis, _ = benchmark_torch_function(
            batch_group_index_select_bwd,
            (
                out_bis,
                concat_grads,
                optim_batch,
            ),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

        time_bwd_gis, _ = benchmark_torch_function(
            batch_group_index_select_bwd,
            (
                concat_out_gis,
                concat_grads,
                optim_group,
            ),
            # pyre-fixme[6]: For 3rd argument expected `bool` but got `int`.
            # pyre-fixme[6]: For 3rd argument expected `str` but got `int`.
            **bench_kwargs,
        )

    if timeline:
        # pyrefly: ignore [missing-attribute]
        prof.export_chrome_trace("index_select_bwd_trace.json")

    logging.info(
        f"torch.index_select forward {time_pyt * 1e6:.2f} us, backward {time_bwd_pyt * 1e6:.2f} us\n"
        f"torch.ops.fbgemm.batch_index_select forward {time_bis * 1e6:.2f} us, backward {time_bwd_bis * 1e6:.2f} us\n"
        f"torch.ops.fbgemm.group_index_select_dim0 forward {time_gis * 1e6:.2f} us, backward {time_bwd_gis * 1e6:.2f} us"
    )


@cli.command()
@click.option("--batch-size", default=8192)
@click.option("--table-size", default=20)
@click.option("--length", default=50)
@click.option("--num-ads", default=100)
@click.option("--dtype", type=click.Choice(["float", "long"]), default="long")
@click.option("--itype", type=click.Choice(["int", "long"]), default="int")
@click.option("--broadcast-indices", type=bool, default=True)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="cat_reorder_batched_ad_indices_{pass}_trace_{ospid}.json",
)
def cat_reorder_batched_ad_indices_bench(
    batch_size: int,
    table_size: int,
    length: int,
    num_ads: int,
    dtype: str,
    itype: str,
    broadcast_indices: bool,
    export_trace: bool,
    trace_url: str,
) -> None:
    assert dtype == "float" or dtype == "long", "Only int and long are supported"
    data_type = torch.int64 if dtype == "long" else torch.float
    data_size = 8 if dtype == "long" else 4

    assert itype == "int" or itype == "long", "Only int and long are supported"

    if broadcast_indices:
        ad_indices = [
            (
                torch.randint(
                    low=0,
                    high=100,
                    size=(table_size * length,),
                )
                .int()
                .to(data_type)
            )
            for _ in range(batch_size)
        ]
        ad_lengths = [
            torch.tensor([length for _ in range(table_size)]).int()
            for _ in range(batch_size)
        ]
    else:
        ad_indices = [
            (
                torch.randint(
                    low=0,
                    high=100,
                    size=(table_size * num_ads * length,),
                )
                .int()
                .to(data_type)
            )
            for _ in range(batch_size)
        ]
        ad_lengths = [
            torch.tensor([length for _ in range(table_size * num_ads)]).int()
            for _ in range(batch_size)
        ]

    batch_offsets = torch.tensor([num_ads * b for b in range(batch_size + 1)]).int()
    num_ads_in_batch = batch_size * num_ads

    # pyre-ignore
    def pass_1(ad_indices, ad_lengths, batch_offsets, num_ads_in_batch):
        cat_ad_lengths = torch.cat(ad_lengths, 0).to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )
        cat_ad_indices = torch.cat(ad_indices, 0).to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )
        batch_offsets = batch_offsets.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )
        reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
            cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast_indices
        )
        cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        reordered_cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            reordered_cat_ad_lengths
        )
        reordered_cat_ad_indices = torch.ops.fbgemm.reorder_batched_ad_indices(
            cat_ad_offsets,
            cat_ad_indices,
            reordered_cat_ad_offsets,
            batch_offsets,
            num_ads_in_batch,
            broadcast_indices,
            batch_size * table_size * num_ads * length,
        )

        return reordered_cat_ad_indices, reordered_cat_ad_lengths

    # process length on device and process indices on device
    # pyre-ignore
    def pass_2(ad_indices, ad_lengths, batch_offsets, num_ads_in_batch):
        cat_ad_lengths = torch.cat(ad_lengths, 0)

        reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
            cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast_indices
        )
        cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        reordered_cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            reordered_cat_ad_lengths
        )
        cat_ad_indices = torch.cat(ad_indices, 0)

        reordered_cat_ad_indices = torch.ops.fbgemm.reorder_batched_ad_indices(
            cat_ad_offsets.to(
                torch.accelerator.current_accelerator(), non_blocking=True
            ),
            cat_ad_indices.to(
                torch.accelerator.current_accelerator(), non_blocking=True
            ),
            reordered_cat_ad_offsets.to(
                torch.accelerator.current_accelerator(), non_blocking=True
            ),
            batch_offsets.to(
                torch.accelerator.current_accelerator(), non_blocking=True
            ),
            num_ads_in_batch,
            broadcast_indices,
            batch_size * table_size * num_ads * length,
        )

        return reordered_cat_ad_indices, reordered_cat_ad_lengths.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )

    # minimize GPU workload + unfused cat + reorder
    # pyre-ignore
    def pass_3(ad_indices, ad_lengths, batch_offsets, num_ads_in_batch):
        cat_ad_lengths = torch.cat(ad_lengths, 0)
        reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
            cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast_indices
        )

        cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        reordered_cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            reordered_cat_ad_lengths
        )
        cat_ad_indices = torch.cat(ad_indices, 0)

        reordered_cat_ad_indices = torch.ops.fbgemm.reorder_batched_ad_indices(
            cat_ad_offsets,
            cat_ad_indices,
            reordered_cat_ad_offsets,
            batch_offsets,
            num_ads_in_batch,
            broadcast_indices,
            batch_size * table_size * num_ads * length,
        )

        return reordered_cat_ad_indices.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        ), reordered_cat_ad_lengths.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )

    # minimize GPU workload + fuse cat + reorder
    # pyre-ignore
    def pass_4(ad_indices, ad_lengths, batch_offsets, num_ads_in_batch):
        cat_ad_lengths = torch.cat(ad_lengths, 0)
        reordered_cat_ad_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
            cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast_indices
        )

        cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths)
        reordered_cat_ad_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            reordered_cat_ad_lengths
        )

        reordered_cat_ad_indices = torch.ops.fbgemm.cat_reorder_batched_ad_indices(
            cat_ad_offsets,
            ad_indices,
            reordered_cat_ad_offsets,
            batch_offsets,
            num_ads_in_batch,
            broadcast_indices,
            batch_size * table_size * num_ads * length,
        )

        return reordered_cat_ad_indices.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        ), reordered_cat_ad_lengths.to(
            torch.accelerator.current_accelerator(), non_blocking=True
        )

    num_bytes = batch_size * table_size * (num_ads + 1) * length * data_size

    def _kineto_trace_handler(p: profile, pass_name: str) -> None:
        p.export_chrome_trace(
            trace_url.format(**{"pass": pass_name}, ospid=os.getpid())
        )

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    # pyre-ignore
    def ben(fn, name, ad_indices, ad_lengths, batch_offsets, num_ads_in_batch):
        with context_factory(lambda p: _kineto_trace_handler(p, name)):
            time, _ = benchmark_torch_function(
                fn,
                (ad_indices, ad_lengths, batch_offsets, num_ads_in_batch),
                num_warmups=50,
                iters=500,
            )
        logging.info(
            f"{name} fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
        )

    ben(pass_1, "pass_1", ad_indices, ad_lengths, batch_offsets, num_ads_in_batch)
    ben(pass_2, "pass_2", ad_indices, ad_lengths, batch_offsets, num_ads_in_batch)
    ben(pass_3, "pass_3", ad_indices, ad_lengths, batch_offsets, num_ads_in_batch)
    ben(pass_4, "pass_4", ad_indices, ad_lengths, batch_offsets, num_ads_in_batch)


@cli.command()
@click.option("--num-segments", default=100)
@click.option("--max-segment-length", default=10000)
@click.option(
    "--emb-dim",
    default=256,
    help="Multiplier applied to each segment length (indices per segment). "
    "Set to 1 to match prod pooling factors; larger values model wider rows.",
)
@click.option(
    "--index-dtype", type=click.Choice(["int", "int64", "float"]), default="float"
)
@click.option("--has-weight", is_flag=True, default=False)
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cuda")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="permute_1d_sparse_data_trace_{ospid}.json",
)
def permute_1d_sparse_data_bench(
    num_segments: int,
    max_segment_length: int,
    emb_dim: int,
    index_dtype: str,
    has_weight: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    """Benchmark permute_1D_sparse_data operator.

    This operator permutes sparse features (indices and optional weights) according
    to a given permutation. Commonly used in recommendation systems to reorder
    embedding tables.
    """
    if index_dtype == "int":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.int32
    elif index_dtype == "int64":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.int64
    elif index_dtype == "float":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.float32
    else:
        raise RuntimeError(f"Does not support data type {index_dtype}")

    # Generate variable-length segments to test vectorization
    lengths = (
        torch.randint(
            low=max_segment_length // 2,
            high=max_segment_length,
            size=(num_segments,),
            dtype=torch.int32,
            device=device,
        )
        * emb_dim
    )
    total_indices = int(lengths.sum().item())
    # Generate indices
    if index_dtype == torch.float32:
        # pyrefly: ignore [no-matching-overload]
        indices = torch.rand(total_indices, dtype=index_dtype, device=device)
    else:
        # pyrefly: ignore [no-matching-overload]
        indices = torch.randint(
            low=0,
            high=2**31 - 1,
            size=(total_indices,),
            dtype=index_dtype,
            device=device,
        )

    # Generate optional weights
    weights = (
        torch.rand(total_indices, dtype=torch.float32, device=device)
        if has_weight
        else None
    )
    # Generate random permutation
    permute_list = list(range(num_segments))
    random.shuffle(permute_list)
    permute = torch.IntTensor(permute_list).to(device)

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    # Wrap the operator to flush CPU L3 cache between iterations when tracing.
    # This produces realistic cold-cache measurements consistent with the GPU path
    # (which already flushes L2 via flush_gpu_cache_size_mb in benchmark_torch_function).
    # The aten::zero_ ops appear as separate cpu_op events in the trace and are
    # filtered out by kernel-pattern matching in the comparison scripts.
    if export_trace and device == "cpu":
        _cpu_cache: torch.Tensor = torch.empty(
            256 * 1024 * 1024 // 4, dtype=torch.float, device="cpu"
        )

        # pyre-ignore[3, 2]
        def _bench_fn(permute, lengths, indices, weights, none_arg):
            _cpu_cache.zero_()
            return torch.ops.fbgemm.permute_1D_sparse_data(
                permute, lengths, indices, weights, none_arg
            )

    else:
        _bench_fn = torch.ops.fbgemm.permute_1D_sparse_data

    # Benchmark the operation
    with context_factory(_kineto_trace_handler):
        time, (permuted_lengths, permuted_indices, permuted_weights) = (
            benchmark_torch_function(
                _bench_fn,
                (permute, lengths, indices, weights, None),
                num_warmups=100,
                iters=1000,
            )
        )

    # Calculate memory bandwidth
    num_bytes = (
        permute.numel() * permute.element_size()
        + lengths.numel() * lengths.element_size()
        + indices.numel() * indices.element_size()
        + permuted_lengths.numel() * permuted_lengths.element_size()
        + permuted_indices.numel() * permuted_indices.element_size()
    )
    if has_weight:
        assert weights is not None
        assert permuted_weights is not None
        num_bytes += (
            weights.numel() * weights.element_size()
            + permuted_weights.numel() * permuted_weights.element_size()
        )

    logging.info(
        "permute_1D_sparse_data_bench ("
        f"num_segments={num_segments}, "
        f"max_segment_length={max_segment_length}, "
        f"total_indices={total_indices}, "
        f"dtype={index_dtype}, "
        f"with_weights={has_weight}, "
        f"device={device})"
    )
    logging.info(
        f"fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
    )


@cli.command()
@click.option("--num-segments", default=40)
@click.option("--batch-size", default=128)
@click.option("--max-segment-length", default=2000)
@click.option(
    "--emb-dim",
    default=256,
    help="Multiplier applied to each segment length (indices per segment). "
    "Set to 1 to match prod pooling factors; larger values model wider rows.",
)
@click.option(
    "--index-dtype",
    type=click.Choice(["int", "int64", "float", "bf16", "fp16"]),
    default="float",
)
@click.option("--has-weight", is_flag=True, default=False)
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cuda")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of kineto trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="permute_2d_sparse_data_trace_{ospid}.json",
    help="Output path for trace file. {ospid} will be replaced with process ID.",
)
def permute_2d_sparse_data_bench(
    num_segments: int,
    batch_size: int,
    max_segment_length: int,
    emb_dim: int,
    index_dtype: str,
    has_weight: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    """Benchmark permute_2D_sparse_data operator.

    This operator permutes 2D sparse features (indices and optional weights) according
    to a given permutation. The lengths tensor must be 2D with shape [T, B] where
    T is the number of tables and B is the batch size. Commonly used in recommendation
    systems to reorder embedding tables.
    """
    if index_dtype == "int":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.int32
    elif index_dtype == "int64":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.int64
    elif index_dtype == "float":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.float32
    elif index_dtype == "bf16":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.bfloat16
    elif index_dtype == "fp16":
        # pyrefly: ignore [bad-assignment]
        index_dtype = torch.float16
    else:
        raise RuntimeError(f"Does not support data type {index_dtype}")

    # Generate variable-length segments to test vectorization
    # lengths must be 2D with shape [T, B] for permute_2D_sparse_data
    # Use int64 to avoid integer overflow when summing large configurations
    # (e.g., num_segments=40, batch_size=512, max_segment_length=2000, emb_dim=256
    # can exceed INT32_MAX ~2.1 billion)
    lengths = (
        torch.randint(
            low=max_segment_length // 2,
            high=max_segment_length,
            size=(num_segments, batch_size),
            dtype=torch.int64,
            device=device,
        )
        * emb_dim
    )
    total_indices = int(lengths.sum().item())
    # pyrefly: ignore [missing-attribute]
    if index_dtype.is_floating_point:
        # pyrefly: ignore [no-matching-overload]
        indices = torch.rand(total_indices, dtype=index_dtype, device=device)
    else:
        # pyrefly: ignore [no-matching-overload]
        indices = torch.randint(
            low=0,
            high=2**31 - 1,
            size=(total_indices,),
            dtype=index_dtype,
            device=device,
        )

    # Generate optional weights
    weights = (
        torch.rand(total_indices, dtype=torch.float32, device=device)
        if has_weight
        else None
    )

    # Generate random permutation over tables (num_segments), not over T*B
    permute_list = list(range(num_segments))
    random.shuffle(permute_list)
    permute = torch.tensor(permute_list, dtype=torch.int32, device=device)

    # Wrap the operator to flush CPU L3 cache between iterations when tracing.
    # This produces realistic cold-cache measurements consistent with the GPU path
    # (which already flushes L2 via flush_gpu_cache_size_mb in benchmark_torch_function).
    # The aten::zero_ ops appear as separate cpu_op events in the trace and are
    # filtered out by kernel-pattern matching in the comparison scripts.
    if export_trace and device == "cpu":
        _cpu_cache: torch.Tensor = torch.empty(
            256 * 1024 * 1024 // 4, dtype=torch.float, device="cpu"
        )

        # pyre-ignore[3, 2]
        def _bench_fn_2d(permute, lengths, indices, weights, none_arg):
            _cpu_cache.zero_()
            return torch.ops.fbgemm.permute_2D_sparse_data(
                permute, lengths, indices, weights, none_arg
            )

    else:
        _bench_fn_2d = torch.ops.fbgemm.permute_2D_sparse_data

    # Benchmark the operation
    # Create a context factory for kineto tracing if export_trace is enabled
    if export_trace:
        import os

        from torch.profiler import profile

        def _kineto_trace_handler(p: profile) -> None:
            trace_url_expanded = trace_url.replace("{ospid}", str(os.getpid()))
            p.export_chrome_trace(trace_url_expanded)

        # pyre-ignore[3]
        def context_factory():
            return profile(on_trace_ready=_kineto_trace_handler)

        with context_factory():
            time, (permuted_lengths, permuted_indices, permuted_weights) = (
                benchmark_torch_function(
                    _bench_fn_2d,
                    (permute, lengths, indices, weights, None),
                    num_warmups=100,
                    iters=1000,
                    device=device,
                )
            )
    else:
        time, (permuted_lengths, permuted_indices, permuted_weights) = (
            benchmark_torch_function(
                _bench_fn_2d,
                (permute, lengths, indices, weights, None),
                num_warmups=100,
                iters=1000,
                device=device,
            )
        )

    # Calculate memory bandwidth
    num_bytes = (
        permute.numel() * permute.element_size()
        + lengths.numel() * lengths.element_size()
        + indices.numel() * indices.element_size()
        + permuted_lengths.numel() * permuted_lengths.element_size()
        + permuted_indices.numel() * permuted_indices.element_size()
    )
    if has_weight:
        assert weights is not None
        assert permuted_weights is not None
        num_bytes += (
            weights.numel() * weights.element_size()
            + permuted_weights.numel() * permuted_weights.element_size()
        )

    logging.info(
        "permute_2D_sparse_data_bench ("
        f"num_tables={num_segments}, "
        f"batch_size={batch_size}, "
        f"max_segment_length={max_segment_length}, "
        f"total_indices={total_indices}, "
        f"dtype={index_dtype}, "
        f"with_weights={has_weight}, "
        f"device={device})"
    )
    logging.info(
        f"fbgemm_gpu time: {time * 1000:.5f} ms ({num_bytes / time / 1e9:.5f} GB/s)"
    )


def _generate_bucketize_lengths(lengths_num: int, indices_num: int) -> list[int]:
    """Sample nonnegative bag lengths whose sum is exactly indices_num."""
    avg_len = indices_num // lengths_num
    lengths = [
        max(0, int(random.gauss(mu=avg_len, sigma=1.0))) for _ in range(lengths_num)
    ]
    sampled_total = sum(lengths)
    if sampled_total == 0:
        lengths = [1] * lengths_num
        sampled_total = lengths_num

    # Rescale the nonnegative draws to the requested total. Carry fractional
    # remainders between bags so rounding doesn't create one oversized bag.
    # A random initial remainder avoids systematically favoring later bags.
    remainder = random.randrange(sampled_total)
    for i, length in enumerate(lengths):
        lengths[i], remainder = divmod(length * indices_num + remainder, sampled_total)
    return lengths


@cli.command()
@click.option("--row-size", default=2560000)
@click.option("--batch-size", default=2048)
@click.option("--indices-num", default=300000)
@click.option("--lengths-num", default=300000)
@click.option("--bucket-num", default=16)
@click.option("--input-precision", type=str, default="long")
@click.option("--sequence/--no-sequence", default=False)
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cpu")
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="block_bucketize_sparse_features_{name}_trace_{ospid}.json",
)
def block_bucketize_sparse_features_bench(
    row_size: int,
    batch_size: int,
    indices_num: int,
    lengths_num: int,
    bucket_num: int,
    input_precision: str,
    sequence: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    dtype = torch.int
    if input_precision == "int":
        dtype = torch.int
    elif input_precision == "long":
        dtype = torch.long
    else:
        raise RuntimeError(f"Does not support data type {input_precision}")

    if batch_size <= 0:
        raise click.BadParameter("must be positive", param_hint="--batch-size")
    lengths_num = lengths_num // batch_size * batch_size
    if not 0 < lengths_num <= indices_num:
        raise click.BadParameter(
            "after rounding down to a multiple of --batch-size, must be "
            "positive and no greater than --indices-num",
            param_hint="--lengths-num",
        )
    indices = torch.randint(0, row_size, (indices_num,), dtype=dtype)
    weights = torch.randint(0, row_size, (indices_num,), dtype=torch.float)
    lengths = torch.tensor(
        _generate_bucketize_lengths(lengths_num, indices_num), dtype=dtype
    )
    bucket_size = math.ceil(row_size / bucket_num)
    block_sizes = torch.tensor([bucket_size] * batch_size, dtype=dtype)

    bucket_pos = [j * bucket_size for j in range(bucket_num + 1)]
    block_bucketize_pos = [
        torch.tensor(bucket_pos, device=device, dtype=dtype)
    ] * batch_size
    test_param = {"uneven": block_bucketize_pos, "even": None}
    print(f"device {device}")

    def _kineto_trace_handler(p: profile, name: str) -> None:
        p.export_chrome_trace(trace_url.format(name=name, ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    for name, is_block_bucketize_pos in test_param.items():
        with context_factory(lambda p, n=name: _kineto_trace_handler(p, n)):
            time, output = benchmark_torch_function(
                torch.ops.fbgemm.block_bucketize_sparse_features,
                (
                    lengths if device == "cpu" else lengths.to(device),
                    indices if device == "cpu" else indices.to(device),
                    False,
                    sequence,
                    block_sizes if device == "cpu" else block_sizes.to(device),
                    bucket_num,
                    (
                        weights
                        if device == "cpu"
                        else (weights.to(device) if weights is not None else None)
                    ),
                    None,
                    -1,  # unused
                    (
                        is_block_bucketize_pos
                        if device == "cpu"
                        else (
                            [i.to(device) for i in is_block_bucketize_pos]
                            if is_block_bucketize_pos is not None
                            else None
                        )
                    ),
                ),
                iters=100,
                device=device,
            )

        num_bytes = 0
        for tensor in [lengths, indices, weights, *block_bucketize_pos, *output]:
            if isinstance(tensor, torch.Tensor):
                num_bytes += (tensor.numel()) * tensor.element_size()

        logging.info(
            f"{name}_block_bucketize_sparse_features forward: {dtype}, {num_bytes} bytes read/write, {time * 1e3} ms, {num_bytes / time / 1e9} GB/s"
        )


@cli.command("pack-segments")
@click.option("--num-segments", default=35, type=click.IntRange(min=1))
@click.option("--segment-length", default=62, type=click.IntRange(min=1))
@click.option("--max-length", default=100, type=click.IntRange(min=1))
@click.option("--num-segments-sweep", default="")
@click.option("--segment-shapes-sweep", default="")
@click.option("--cell-size", default=128, type=click.IntRange(min=1))
@click.option(
    "--data-type", type=click.Choice(["float", "half", "bfloat16"]), default="float"
)
@click.option("--length-type", type=click.Choice(["int", "long"]), default="long")
@click.option("--warmups", default=1000, type=click.IntRange(min=0))
@click.option("--iterations", default=20000, type=click.IntRange(min=1))
@click.option("--flush-gpu-cache-size-mb", default=0, type=click.IntRange(min=0))
def pack_segments_bench(
    num_segments: int,
    segment_length: int,
    max_length: int,
    num_segments_sweep: str,
    segment_shapes_sweep: str,
    cell_size: int,
    data_type: str,
    length_type: str,
    warmups: int,
    iterations: int,
    flush_gpu_cache_size_mb: int,
) -> None:
    if not torch.cuda.is_available():
        raise click.UsageError("pack-segments requires a CUDA or ROCm device")

    device = torch.device(torch.accelerator.current_accelerator() or "cuda")
    device_properties = torch.cuda.get_device_properties(device)
    gpu_arch = getattr(device_properties, "gcnArchName", "unknown")
    num_segments_values = (
        [int(value) for value in num_segments_sweep.split(",")]
        if num_segments_sweep
        else [num_segments]
    )
    segment_shapes = (
        [
            tuple(int(value) for value in shape.split(":"))
            for shape in segment_shapes_sweep.split(",")
        ]
        if segment_shapes_sweep
        else [(segment_length, max_length)]
    )
    if any(len(shape) != 2 for shape in segment_shapes):
        raise click.BadParameter(
            "expected comma-separated segment_length:max_length pairs",
            param_hint="--segment-shapes-sweep",
        )
    data_dtype = {
        "float": torch.float32,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
    }[data_type]
    length_dtype = {"int": torch.int32, "long": torch.int64}[length_type]
    for current_num_segments in num_segments_values:
        for current_segment_length, current_max_length in segment_shapes:
            lengths = torch.full(
                (current_num_segments,),
                current_segment_length,
                dtype=length_dtype,
                device=device,
            )
            t_input = torch.randn(
                current_num_segments * current_segment_length,
                cell_size,
                dtype=data_dtype,
                device=device,
            )

            def run(
                t_input: torch.Tensor = t_input,
                lengths: torch.Tensor = lengths,
                current_max_length: int = current_max_length,
            ) -> torch.Tensor:
                return torch.ops.fbgemm.pack_segments(
                    t_input, lengths, current_max_length
                )

            with torch.inference_mode():
                elapsed, output = benchmark_torch_function(
                    run,
                    (),
                    flush_gpu_cache_size_mb=flush_gpu_cache_size_mb,
                    num_warmups=warmups,
                    iters=iterations,
                    device=str(device),
                    name="pack_segments",
                )

            input_elements_read = (
                current_num_segments
                * min(current_segment_length, current_max_length)
                * cell_size
            )
            logical_bytes = (
                input_elements_read * t_input.element_size()
                + output.numel() * output.element_size()
            )
            logger.info(
                "pack_segments: %.3f us, %.3f GB/s, device=%s, arch=%s, "
                "num_segments=%d, segment_length=%d, max_length=%d, cell_size=%d, "
                "data_type=%s, length_type=%s, flush_gpu_cache_size_mb=%d",
                elapsed * 1e6,
                logical_bytes / elapsed / 1e9,
                torch.cuda.get_device_name(device),
                gpu_arch,
                current_num_segments,
                current_segment_length,
                current_max_length,
                cell_size,
                data_type,
                length_type,
                flush_gpu_cache_size_mb,
            )


if __name__ == "__main__":
    cli()

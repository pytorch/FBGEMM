# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

import functools
import logging
import os
import random
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import click
import fbgemm_gpu
import torch
from fbgemm_gpu.bench.bench_utils import benchmark_torch_function
from torch.profiler import profile, schedule

logger: logging.Logger = logging.getLogger()
logger.setLevel(logging.INFO)

# pyre-fixme[16]: Module `fbgemm_gpu` has no attribute `open_source`.
open_source: bool = getattr(fbgemm_gpu, "open_source", False)

if not open_source:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_pooled_embedding_ops_cpu"
    )
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_pooled_embedding_ops_gpu"
    )
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_multi_embedding_ops_cpu"
    )
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_multi_embedding_ops_gpu"
    )


@click.group()
def cli() -> None:
    pass


@dataclass
class JaggedTensor:
    """
    A simple wrapper class around jagged tensors for benchmarking purposes.
    Jagged tensors are a tensor of variable length vectors.  They are
    represented as a tuple of (values, lengths, offsets) where values is a 2D
    tensor of shape (total_lengths, embedding_dim) and lengths is a 1D tensor
    of shape (batch_size,) containing the length of each row in the batch.
    Offsets is a 1D tensor of shape (batch_size + 1,) containing the offset of
    each row.
    """

    values: torch.Tensor
    lengths: torch.Tensor
    offsets: torch.Tensor
    batch_size: int
    embedding_dim: int
    max_len: int

    @property
    def total_lengths(self) -> int:
        return int(self.lengths.sum().item())

    @staticmethod
    def rand_2d(
        batch_size: int,
        embedding_dim: int,
        max_len: int,
        elem_type: str,
        device: str = "cuda",
    ) -> JaggedTensor:
        """
        Generate a random JaggedTensor with 2D values.

        Args:
            device: Device to place tensors on ("cuda" or "cpu").
        """
        # Each row in the batch has different length
        lengths = torch.randint(max_len, size=(batch_size,))
        total_lengths = int(lengths.sum())

        # Compute the offsets
        offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)

        # Set dtype
        dtype = (
            torch.float16
            if elem_type == "half" or elem_type == "float16"
            else torch.float32
        )

        values_2d = torch.rand(total_lengths, embedding_dim, dtype=dtype)

        if device == "cuda" and torch.cuda.is_available():
            values_2d = values_2d.cuda()
            offsets = offsets.cuda()

        return JaggedTensor(
            values_2d, lengths, offsets, batch_size, embedding_dim, max_len
        )

    def to_dense(self) -> torch.Tensor:
        """
        Convert the JaggedTensor into a dense tensor.
        """
        if self.values.dim() == 2:
            return torch.ops.fbgemm.jagged_2d_to_dense(
                self.values, self.offsets, self.max_len
            )
        elif self.values.dim() == 1:
            return torch.ops.fbgemm.jagged_1d_to_dense(
                self.values, self.offsets, self.max_len, padding_value=0
            )
        else:
            raise RuntimeError(f"Unsupported JaggedTensor dim {self.values.dim()}")

    def as_nested(self) -> torch.Tensor:
        """
        Convert the JaggedTensor into a PyTorch NestedTensor.
        """
        tensors = []

        for i in range(1, len(self.offsets)):
            tensors.append(self.values[self.offsets[i - 1] : self.offsets[i],])

        return torch.nested.nested_tensor(tensors)

    def nbytes(self) -> int:
        """
        Return the number of bytes used by the JaggedTensor.
        """
        offsets_nbytes = self.offsets.numel() * self.offsets.element_size()
        values_nbytes = self.values.numel() * self.values.element_size()
        return offsets_nbytes + values_nbytes


def dense_to_nested(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """
    Convert a dense tensor into a PyTorch NestedTensor.
    """
    return torch.nested.nested_tensor(
        [values[i][: lengths[i],] for i in range(len(lengths))]
    )


def bench_jagged_2d_to_dense(jten: JaggedTensor) -> None:
    logging.info("######## Jagged (2D) to Dense ########")

    time, output = benchmark_torch_function(
        jten.to_dense,
        (),
        iters=1000,
    )

    dense_nbytes = output.numel() * output.element_size()
    num_bytes = jten.nbytes() + dense_nbytes
    logging.info(f"FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    nten = jten.as_nested()
    time, output = benchmark_torch_function(
        torch.nested.to_padded_tensor,
        (nten, 0.0, (jten.batch_size, jten.max_len, jten.embedding_dim)),
        iters=1000,
    )

    nten_bytes = nten.numel() * nten.element_size()
    dense_nbytes = output.numel() * output.element_size()
    num_bytes = nten_bytes + dense_nbytes
    logging.info(f"PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s")
    logging.info("")


def bench_dense_to_jagged_2d(jten: JaggedTensor) -> None:
    logging.info("######## Dense to Jagged (2D) ########")

    dense_values = jten.to_dense()

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.dense_to_jagged,
        (dense_values, [jten.offsets], jten.total_lengths),
        iters=1000,
    )

    dense_nbytes = dense_values.numel() * dense_values.element_size()
    output_nbytes = output[0].numel() * output[0].element_size()
    offsets_nbytes = jten.offsets.numel() * jten.offsets.element_size()
    num_bytes = dense_nbytes + output_nbytes + offsets_nbytes
    logging.info(f"FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    time, output = benchmark_torch_function(
        dense_to_nested,
        (dense_values, jten.lengths),
        iters=1000,
    )

    output_nbytes = output.numel() * output.element_size()
    num_bytes = dense_nbytes + output_nbytes
    logging.info(f"PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s")
    logging.info("")


def bench_jagged_dense_elementwise_op_jagged_output(jten: JaggedTensor) -> None:
    logging.info("######## Jagged (x) Dense -> Jagged ########")

    def nested_tensor_add(
        jagged_x: JaggedTensor, nested_x: torch.Tensor, dense_y: torch.Tensor
    ) -> torch.Tensor:
        return nested_x + dense_to_nested(
            dense_y,
            jagged_x.lengths,
        )

    def nested_tensor_mul(
        jagged_x: JaggedTensor, nested_x: torch.Tensor, dense_y: torch.Tensor
    ) -> torch.Tensor:
        return nested_x * dense_to_nested(
            dense_y,
            jagged_x.lengths,
        )

    offsets_nbytes = jten.offsets.numel() * jten.offsets.element_size()
    values_nbytes = jten.values.numel() * jten.values.element_size()
    num_bytes = offsets_nbytes + 3 * values_nbytes

    time, jagged_output = benchmark_torch_function(
        torch.ops.fbgemm.jagged_dense_elementwise_add_jagged_output,
        (jten.values, [jten.offsets], jten.to_dense()),
        iters=1000,
    )
    logging.info(f"(Add) FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    time, nested_output = benchmark_torch_function(
        nested_tensor_add,
        (jten, jten.as_nested(), jten.to_dense()),
        iters=1000,
    )
    logging.info(
        f"(Add) PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s"
    )

    time, jagged_output = benchmark_torch_function(
        torch.ops.fbgemm.jagged_dense_elementwise_mul,
        (jten.values, [jten.offsets], jten.to_dense()),
        iters=1000,
    )
    logging.info(f"(Mul) FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    time, nested_output = benchmark_torch_function(
        nested_tensor_mul,
        (jten, jten.as_nested(), jten.to_dense()),
        iters=1000,
    )
    logging.info(
        f"(Mul) PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s"
    )
    logging.info("")


def bench_jagged_dense_dense_elementwise_add_jagged_output(jten: JaggedTensor) -> None:
    logging.info("######## Jagged + Dense + Dense -> Jagged ########")

    def nested_tensor_add(
        jagged_x: JaggedTensor,
        nested_x: torch.Tensor,
        dense_y0: torch.Tensor,
        dense_y1: torch.Tensor,
    ) -> torch.Tensor:
        return (
            nested_x
            + dense_to_nested(
                dense_y0,
                jagged_x.lengths,
            )
            + dense_to_nested(
                dense_y1,
                jagged_x.lengths,
            )
        )

    offsets_nbytes = jten.offsets.numel() * jten.offsets.element_size()
    values_nbytes = jten.values.numel() * jten.values.element_size()
    num_bytes = offsets_nbytes + 4 * values_nbytes

    output = jten.to_dense()
    time, jagged_output = benchmark_torch_function(
        torch.ops.fbgemm.jagged_dense_dense_elementwise_add_jagged_output,
        (jten.values, [jten.offsets], output, output * output),
        iters=1000,
    )
    logging.info(f"FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    time, nested_output = benchmark_torch_function(
        nested_tensor_add,
        (jten, jten.as_nested(), output, output * output),
        iters=1000,
    )
    logging.info(f"PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s")
    logging.info("")


def bench_jagged_1d_to_dense(jten: JaggedTensor) -> None:
    logging.info("######## Jagged (1D) to Dense ########")

    # pyre-fixme[6]: For 1st param expected `Union[list[int], Size,
    #  typing.tuple[int, ...]]` but got `bool | float | int`.
    # Place values on the same device as offsets to respect the --device flag
    jten.values = torch.rand(jten.total_lengths, device=jten.offsets.device)

    time, output = benchmark_torch_function(
        jten.to_dense,
        (),
        iters=1000,
    )

    dense_nbytes = output.numel() * output.element_size()
    num_bytes = jten.nbytes() + dense_nbytes
    logging.info(f"FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    nten = jten.as_nested()
    time, output = benchmark_torch_function(
        torch.nested.to_padded_tensor,
        # For 1D jagged tensors, dense output shape is (batch_size, max_len)
        (nten, 0.0, (jten.batch_size, jten.max_len)),
        iters=1000,
    )

    nten_bytes = nten.numel() * nten.element_size()
    num_bytes = nten_bytes + dense_nbytes
    logging.info(f"PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s")
    logging.info("")


def bench_dense_to_jagged_1d(jten: JaggedTensor) -> None:
    logging.info("######## Dense to Jagged (1D) ########")

    # NOTE: This always uses float32 regardless of --elem-type, because
    # torch.rand() defaults to float32.  The tritonbench port
    # (dense_to_jagged_1d) fixes this by properly supporting --elem-type.
    # pyre-fixme[6]: For 1st param expected `Union[list[int], Size,
    #  typing.tuple[int, ...]]` but got `bool | float | int`.
    jten.values = torch.rand(jten.total_lengths, device=jten.offsets.device)
    dense_values = jten.to_dense()

    dense_1d = torch.unsqueeze(dense_values, -1)
    time, jagged_output = benchmark_torch_function(
        torch.ops.fbgemm.dense_to_jagged,
        (dense_1d, [jten.offsets], jten.total_lengths),
        iters=1000,
    )

    dense_1d_nbytes = dense_1d.numel() * dense_1d.element_size()
    offsets_nbytes = jten.offsets.numel() * jten.offsets.element_size()
    jagged_output_bytes = jagged_output[0].numel() * jagged_output[0].element_size()
    num_bytes = offsets_nbytes + dense_1d_nbytes + jagged_output_bytes
    logging.info(f"FBGEMM JaggedTensor: {time} sec {num_bytes / time / 1e9} GB/s")

    time, output = benchmark_torch_function(
        dense_to_nested,
        (dense_1d, jten.lengths),
        iters=1000,
    )

    nten_nbytes = output.numel() * output.element_size()
    num_bytes = dense_1d_nbytes + nten_nbytes
    logging.info(f"PyTorch NestedTensor: {time} sec {num_bytes / time / 1e9} GB/s")
    logging.info("")


@cli.command()
@click.option("--batch-size", type=int, default=128)
@click.option("--embedding-dim", type=int, default=128)
@click.option("--max-len", type=int, default=128)
@click.option("--elem-type", type=str, default="half")
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run the benchmark on. Default is cuda.",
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
    default="dense_to_jagged_device_trace_{ospid}.json",
)
@click.option(
    "--only",
    type=str,
    default=None,
    help="Comma-separated list of sub-benchmark names to run (e.g. "
    "'bench_dense_to_jagged_1d'). Default: run all.",
)
def device(
    batch_size: int,
    embedding_dim: int,
    max_len: int,
    elem_type: str,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
    only: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA requested but not available.")

    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    jtensor = JaggedTensor.rand_2d(
        batch_size, embedding_dim, max_len, elem_type, device=device
    )

    def _kineto_trace_handler(p: profile) -> None:
        p.export_chrome_trace(trace_url.format(ospid=os.getpid()))

    def _export_kineto_trace(
        fn: Callable[[], None],
        bench_name: str,
        num_warmup: int = 100,
        num_active: int = 5,
    ) -> None:
        if not export_trace:
            return
        is_cuda = device != "cpu"

        # Warmup outside profiler context to avoid CUPTI hook overhead.
        # Even during the profiler's "wait" phase, CUPTI callbacks remain
        # registered and add measurable overhead to memory-bound kernels
        # (e.g. float32 generic path).
        for _ in range(num_warmup):
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)

        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=_kineto_trace_handler,
        ) as prof:
            for _ in range(num_active):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()

    all_benchmarks = {
        "bench_jagged_2d_to_dense": bench_jagged_2d_to_dense,
        "bench_dense_to_jagged_2d": bench_dense_to_jagged_2d,
        "bench_jagged_dense_elementwise_op_jagged_output": bench_jagged_dense_elementwise_op_jagged_output,
        "bench_jagged_dense_dense_elementwise_add_jagged_output": bench_jagged_dense_dense_elementwise_add_jagged_output,
        "bench_jagged_1d_to_dense": bench_jagged_1d_to_dense,
        "bench_dense_to_jagged_1d": bench_dense_to_jagged_1d,
    }

    # Map bench name -> trace callable for schedule-based trace capture
    trace_callables: dict[str, Callable[[], None]] = {}

    if only:
        selected = [name.strip() for name in only.split(",")]
        for name in selected:
            if name not in all_benchmarks:
                raise click.UsageError(
                    f"Unknown benchmark '{name}'. "
                    f"Available: {', '.join(all_benchmarks.keys())}"
                )
        benchmarks_to_run = {k: v for k, v in all_benchmarks.items() if k in selected}
    else:
        benchmarks_to_run = all_benchmarks

    # Phase 1: Timing — run bench_*() outside any profiling context
    for fn in benchmarks_to_run.values():
        fn(jtensor)

    # Phase 2: Trace capture — build trace callables and run schedule-based profiling
    if export_trace:
        # Prepare inputs for each benchmark's trace callable
        dense_2d = jtensor.to_dense()
        dense_2d_squared = dense_2d * dense_2d
        jtensor_1d_values = torch.rand(
            # pyre-fixme[6]: For 1st param expected `Union[list[int], Size,
            #  typing.tuple[int, ...]]` but got `bool | float | int`.
            jtensor.total_lengths,
            device=jtensor.offsets.device,
        )
        dense_1d_raw = torch.ops.fbgemm.jagged_1d_to_dense(
            jtensor_1d_values, jtensor.offsets, jtensor.max_len, padding_value=0
        )
        dense_1d = torch.unsqueeze(dense_1d_raw, -1)

        trace_callables = {
            "bench_jagged_2d_to_dense": lambda: torch.ops.fbgemm.jagged_2d_to_dense(
                jtensor.values, jtensor.offsets, jtensor.max_len
            ),
            "bench_dense_to_jagged_2d": lambda: torch.ops.fbgemm.dense_to_jagged(
                dense_2d, [jtensor.offsets], jtensor.total_lengths
            ),
            "bench_jagged_dense_elementwise_op_jagged_output": lambda: torch.ops.fbgemm.jagged_dense_elementwise_add_jagged_output(
                jtensor.values, [jtensor.offsets], dense_2d
            ),
            "bench_jagged_dense_dense_elementwise_add_jagged_output": lambda: torch.ops.fbgemm.jagged_dense_dense_elementwise_add_jagged_output(
                jtensor.values, [jtensor.offsets], dense_2d, dense_2d_squared
            ),
            "bench_jagged_1d_to_dense": lambda: torch.ops.fbgemm.jagged_1d_to_dense(
                jtensor_1d_values,
                jtensor.offsets,
                jtensor.max_len,
                padding_value=0,
            ),
            "bench_dense_to_jagged_1d": lambda: torch.ops.fbgemm.dense_to_jagged(
                dense_1d, [jtensor.offsets], jtensor.total_lengths
            ),
        }

        for name in benchmarks_to_run:
            if name in trace_callables:
                _export_kineto_trace(trace_callables[name], name)


@cli.command()
@click.option("--batch-size", type=int, default=1)
@click.option("--h-dim", type=int, default=3)
@click.option("--embedding-dim", type=int, default=16)
@click.option("--max-len", type=int, default=10)
@click.option("--elem-type", type=str, default="half")
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run the benchmark on. Default is cuda.",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="batched_dense_vec_jagged_2d_mul_trace_{ospid}.json",
)
def batched_dense_vec_jagged_2d_mul(
    batch_size: int,
    h_dim: int,
    embedding_dim: int,
    max_len: int,
    elem_type: str,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA requested but not available.")

    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    lengths = torch.randint(2 * max_len, size=(batch_size,))  # Allow for truncation
    total_lengths = int(lengths.sum())
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    dtype = (
        torch.float16
        if elem_type == "half" or elem_type == "float16"
        else torch.float32
    )
    values_2d = torch.rand(total_lengths, h_dim * embedding_dim, dtype=dtype)
    dense = torch.rand(batch_size * h_dim, max_len, dtype=dtype)
    if device == "cuda":
        offsets = offsets.cuda()
        values_2d = values_2d.cuda()
        dense = dense.cuda()

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.batched_dense_vec_jagged_2d_mul,
        (dense, values_2d, offsets),
        iters=1000,
    )

    # Account for the fact that each matmul inner dim was limited to max_len
    computed_lengths = torch.minimum(lengths, torch.ones(batch_size) * max_len)
    total_computed_lengths = computed_lengths.sum().item()
    num_flops = total_computed_lengths * h_dim * embedding_dim * 2.0
    logging.info(
        f"batched_dense_vec_jagged_2d_mul {time} sec {num_flops / time / 1e9} GFLOP/s"
    )

    if export_trace:
        is_cuda = device != "cpu"

        # pyre-fixme[53]: Captured variable `dense` is not annotated.
        # pyre-fixme[53]: Captured variable `values_2d` is not annotated.
        # pyre-fixme[53]: Captured variable `offsets` is not annotated.
        def fn() -> torch.Tensor:
            return torch.ops.fbgemm.batched_dense_vec_jagged_2d_mul(
                dense, values_2d, offsets
            )

        for _ in range(100):
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)
        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        num_active = 5
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()


@cli.command()
@click.option("--batch-size", type=int, default=1024)
@click.option("--max-len", type=int, default=10)
@click.option("--dtype", type=str, default="float")
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu"]),
    default="cpu",
    help="Device to run the benchmark on. CPU-only (no CUDA kernel exists).",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="jagged_1d_to_truncated_values_trace_{ospid}.json",
)
def jagged_1d_to_truncated_values(
    batch_size: int,
    max_len: int,
    dtype: str,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    if max_len <= 0:
        raise click.UsageError("max_len must be positive.")
    if batch_size <= 0:
        raise click.UsageError("batch_size must be positive.")

    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    lengths = torch.randint(2 * max_len, size=(batch_size,))  # Allow for truncation
    total_lengths = int(lengths.sum())
    torch_dtype = torch.float16 if dtype in ["half", "float16"] else torch.float32
    values = torch.rand(total_lengths, dtype=torch_dtype)

    def ref(values: torch.Tensor, lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        dense_values = torch.ops.fbgemm.jagged_to_padded_dense(
            values,
            [torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)],
            [max_len],
            padding_value=0,
        )
        truncated_lengths = torch.clamp(lengths, max=max_len)
        mask2d = torch.arange(max_len).expand(
            batch_size, -1
        ) < truncated_lengths.unsqueeze(-1)
        return dense_values[mask2d].view(-1)

    time_ref, output_ref = benchmark_torch_function(
        ref,
        (values, lengths, max_len),
    )

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.jagged_1d_to_truncated_values,
        (values, lengths, max_len),
    )

    torch.testing.assert_close(output, output_ref)

    bytes = (values.numel() + output.numel()) * (
        4 if torch_dtype == torch.float else 2
    ) + lengths.numel() * 4

    logging.info(f"reference {time_ref} sec {bytes / time_ref / 1e9} GB/s")
    logging.info(f"truncate_jagged_1d {time} sec {bytes / time / 1e9} GB/s")

    if export_trace:

        # pyre-fixme[53]: Captured variable `values` is not annotated.
        # pyre-fixme[53]: Captured variable `lengths` is not annotated.
        def fn() -> torch.Tensor:
            return torch.ops.fbgemm.jagged_1d_to_truncated_values(
                values, lengths, max_len
            )

        for _ in range(100):
            fn()
        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        num_active = 5
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                prof.step()


def split_sizes(total: int, min_size: int, max_size: int) -> list[int]:
    sizes = []
    while total > 0:
        size = min(random.randint(min_size, max_size), total)
        sizes.append(size)
        total -= size
    return sizes


def random_mask(lengths: torch.Tensor) -> torch.Tensor:
    return torch.randint(2, (int(lengths.sum()),)) > 0


def contiguous_mask(lengths: torch.Tensor) -> torch.Tensor:
    kept = (torch.rand(lengths.numel()) * (lengths + 1)).long()
    start = (torch.rand(lengths.numel()) * (lengths - kept + 1)).long()
    offsets = torch.cumsum(lengths, 0) - lengths
    position = torch.arange(int(lengths.sum())) - offsets.repeat_interleave(lengths)
    return (position >= start.repeat_interleave(lengths)) & (
        position < (start + kept).repeat_interleave(lengths)
    )


def generate_one_input(
    size: int,
    row_size: tuple[int, int],
    generate_mask: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor(split_sizes(size, *row_size), dtype=torch.long)
    values = torch.randint(2**16, (size,), dtype=torch.long)
    return values, lengths, generate_mask(lengths)


def run_all(
    f: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ],
    inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [f(values, lengths, mask) for values, lengths, mask in inputs]


@cli.command()
@click.option(
    "--tensor-size",
    type=(click.IntRange(min=1), click.IntRange(min=1)),
    default=(1, 10000),
    help="Range of the number of elements of each input.",
)
@click.option(
    "--row-size",
    type=(click.IntRange(min=0), click.IntRange(min=1)),
    default=(1, 10000),
    help="Range of the number of elements of each row.",
)
@click.option(
    "--mask-pattern",
    type=click.Choice(["random", "contiguous"]),
    default="random",
    help="random: every element is kept with probability 1/2. "
    "contiguous: every row keeps one run of elements at a random position.",
)
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu"]),
    default="cpu",
    help="Device to run the benchmark on. CPU-only (no CUDA kernel exists).",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="masked_select_jagged_1d_trace_{ospid}.json",
)
def masked_select_jagged_1d(
    tensor_size: tuple[int, int],
    row_size: tuple[int, int],
    mask_pattern: str,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    generate_mask = random_mask if mask_pattern == "random" else contiguous_mask
    inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [
        generate_one_input(size, row_size, generate_mask)
        for size in split_sizes(2**20, *tensor_size)
    ]

    def ref(
        values: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        masked_values_ref = values[mask]
        cum_count = torch.cumsum(mask, 0)
        cum_count = torch.cat((cum_count, torch.tensor([0], device=values.device)))
        cum_length = cum_count[torch.cumsum(lengths, 0) - 1]
        cum_length_shift_right = torch.roll(cum_length, 1)
        cum_length_shift_right[0] = 0
        masked_lengths_ref = cum_length - cum_length_shift_right
        return masked_values_ref, masked_lengths_ref

    time_ref, outputs_ref = benchmark_torch_function(
        run_all,
        (ref, inputs),
    )

    time, outputs = benchmark_torch_function(
        run_all,
        (torch.ops.fbgemm.masked_select_jagged_1d, inputs),
    )

    for (masked_values, masked_lengths), (
        masked_values_ref,
        masked_lengths_ref,
    ) in zip(outputs, outputs_ref):
        torch.testing.assert_close(masked_values, masked_values_ref)
        torch.testing.assert_close(masked_lengths, masked_lengths_ref)

    logging.info(f"{len(inputs)} inputs")
    logging.info(f"reference {time_ref} sec")
    logging.info(f"masked_select_jagged_1d {time} sec")

    if export_trace:

        def fn() -> list[tuple[torch.Tensor, torch.Tensor]]:
            return run_all(torch.ops.fbgemm.masked_select_jagged_1d, inputs)

        num_warmup = 2
        num_active = 10

        for _ in range(num_warmup):
            fn()

        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                prof.step()


@cli.command()
@click.option("--num-batches", type=int, default=40)
@click.option("--max-seq-length", type=int, default=400)
@click.option("--input-batch-size", type=int, default=1024)
@click.option("--output-batch-size", type=int, default=512)
@click.option("--jagged-tensor-type", type=str, default="float")
@click.option("--has-weights", is_flag=True, default=False)
@click.option("--weight-type", type=str, default="float")
@click.option("--use-selected-lengths-sum", is_flag=True, default=False)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling. Default is False.",
)
@click.option(
    "--trace-url",
    type=str,
    default="keyed_jagged_index_select_dim1_{phase}_trace_{ospid}.json",
)
@click.option("--iters", type=int, default=1000)
@click.option("--baseline/--skip-baseline", default=True)
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=str,
    default="cuda",
    help="Device to run the benchmark on (default: cuda).",
)
def keyed_jagged_index_select_dim1(
    num_batches: int,
    max_seq_length: int,
    input_batch_size: int,
    output_batch_size: int,
    jagged_tensor_type: str,
    has_weights: bool,
    weight_type: str,
    use_selected_lengths_sum: bool,
    export_trace: bool,
    trace_url: str,
    iters: int,
    baseline: bool,
    manual_seed: bool,
    device: str,
) -> None:
    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    jagged_tensor_types = {
        "float": torch.float,
        "half": torch.half,
        "int": torch.int,
        "long": torch.long,
    }
    weight_types = {"float": torch.float, "half": torch.half}

    if jagged_tensor_type not in jagged_tensor_types.keys():
        raise AssertionError(
            f"--jagged-tensor-type ({jagged_tensor_type}) is not supported"
        )
    if weight_type not in weight_types.keys():
        raise AssertionError(f"--weight-type ({weight_type}) is not supported")

    jagged_tensor_dtype = jagged_tensor_types[jagged_tensor_type]
    is_float = jagged_tensor_dtype in [torch.float, torch.half]
    weight_dtype = weight_types[weight_type]

    torch.manual_seed(42)

    lengths = torch.randint(
        low=0,
        high=max_seq_length,
        size=(input_batch_size * num_batches,),
        dtype=torch.long,
        device=device,
    )
    # Imitate KeyedJaggedTensor offsets
    offsets = torch.concat(
        [
            torch.zeros(1, dtype=torch.long, device=device),
            lengths.cumsum(0),
        ]
    )
    indices = torch.randint(
        low=0,
        high=1,
        size=(output_batch_size,),
        dtype=torch.long,
        device=device,
    )
    if is_float:
        values = torch.rand(
            int(offsets[-1].item()),
            dtype=jagged_tensor_dtype,
            device=device,
        )
    else:
        values = torch.randint(
            2**16,
            (int(offsets[-1].item()),),
            dtype=jagged_tensor_dtype,
            device=device,
        )
    weights = (
        torch.rand(
            int(offsets[-1].item()),
            dtype=weight_dtype,
            device=device,
        )
        if has_weights
        else None
    )

    if use_selected_lengths_sum:
        length_indices = torch.cat(
            [indices + i * input_batch_size for i in range(num_batches)]
        )
        selected_lengths_sum = (
            torch.index_select(lengths, 0, length_indices).sum().item()
        )
    else:
        selected_lengths_sum = None

    # Only float tensors can require grad
    if is_float:
        values.requires_grad = True

    def _kineto_trace_handler(p: profile, phase: str) -> None:
        p.export_chrome_trace(trace_url.format(phase=phase, ospid=os.getpid()))

    # pyre-ignore[3]
    def context_factory(on_trace_ready: Callable[[profile], None]):
        return profile(on_trace_ready=on_trace_ready) if export_trace else nullcontext()

    with context_factory(lambda p: _kineto_trace_handler(p, "fwd")):
        time, output = benchmark_torch_function(
            torch.ops.fbgemm.keyed_jagged_index_select_dim1,
            (
                values,
                lengths,
                offsets,
                indices,
                input_batch_size,
                weights,
                selected_lengths_sum,
            ),
            iters=iters,
        )
        output = output[0]

    # Prepare inputs for the reference run
    ref_inputs = []
    for k in range(num_batches):
        key_lengths = lengths[k * input_batch_size : (k + 1) * input_batch_size]
        start_offset = offsets[k * input_batch_size]
        end_offset = offsets[(k + 1) * input_batch_size]
        key_values = values[start_offset:end_offset].view(-1, 1)
        if has_weights:
            # pyre-ignore[16]
            key_weights = weights[start_offset:end_offset].view(-1, 1)
        else:
            key_weights = torch.empty(0)
        ref_inputs.append((key_values, key_lengths, indices, key_weights))

    def keyed_jagged_index_select_dim1_ref(
        inputs: list[torch.Tensor],
        has_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = []
        output_weights = []
        for key_values, key_lengths, indices, _ in inputs:
            outputs.append(
                torch.ops.fbgemm.jagged_index_select(key_values, key_lengths, indices)[
                    0
                ].view(-1)
            )
        if has_weights:
            for _, key_lengths, indices, key_weights in inputs:
                output_weights.append(
                    torch.ops.fbgemm.jagged_index_select(
                        key_weights, key_lengths, indices
                    )[0].view(-1)
                )
        return torch.concat(outputs), (
            torch.concat(output_weights) if has_weights else torch.empty(0)
        )

    time_ref = None
    if baseline:
        time_ref, output_ref = benchmark_torch_function(
            keyed_jagged_index_select_dim1_ref, (ref_inputs, has_weights), iters=iters
        )
        output_ref = output_ref[0]

    logging.info(
        f"keyed_jagged_index_select_dim1 forward time: {time * 1e3} ms, ref {time_ref * 1e3 if time_ref is not None else 'N/A'}"
    )

    if not is_float:
        return

    grad = torch.rand_like(output)

    with context_factory(lambda p: _kineto_trace_handler(p, "bwd")):
        time, _ = benchmark_torch_function(
            functools.partial(output.backward, retain_graph=True), (grad,), iters=iters
        )
    if baseline:
        time_ref, _ = benchmark_torch_function(
            # pyrefly: ignore [unbound-name]
            functools.partial(output_ref.backward, retain_graph=True),
            (grad,),
            iters=iters,
        )
    logging.info(
        f"keyed_jagged_index_select_dim1 backward time: {time * 1e3} ms, ref {time_ref * 1e3 if time_ref is not None else 'N/A'}"
    )


@cli.command()
@click.option("--max-seq-length", type=int, default=400)
@click.option("--input-batch-size", type=int, default=1024)
@click.option("--slice-length", type=int, default=10)
@click.option("--jagged-tensor-type", type=str, default="float")
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu"]),
    default="cpu",
    help="Device to run the benchmark on. CPU-only (no CUDA kernel exists).",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="jagged_slice_cpu_trace_{ospid}.json",
)
def jagged_slice_cpu(
    max_seq_length: int,
    input_batch_size: int,
    slice_length: int,
    jagged_tensor_type: str,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    jagged_tensor_types = {
        "float": torch.float,
        "half": torch.half,
        "int": torch.int,
        "long": torch.long,
    }

    if jagged_tensor_type not in jagged_tensor_types.keys():
        raise AssertionError(
            f"--jagged-tensor-type ({jagged_tensor_type}) is not supported"
        )

    jagged_tensor_dtype = jagged_tensor_types[jagged_tensor_type]
    is_float = jagged_tensor_dtype in [torch.float, torch.half]

    lengths = torch.randint(
        low=0,
        high=max_seq_length,
        size=(input_batch_size,),
        dtype=torch.long,
    )
    start_list = [random.randint(0, max(len_ - 1, 0)) for len_ in lengths.tolist()]
    start = torch.tensor(start_list)

    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    if is_float:
        values = torch.rand(
            int(offsets[-1].item()),
            dtype=jagged_tensor_dtype,
        )
    else:
        values = torch.randint(
            2**16,
            (int(offsets[-1].item()),),
            dtype=jagged_tensor_dtype,
        )

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.jagged_slice,
        (values, lengths, start, slice_length),
        iters=1000,
    )

    def jagged_slice_ref(
        x_values: torch.Tensor,
        offsets: torch.Tensor,
        start: torch.Tensor,
        max_L: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_offsets_ = max_L + start + offsets[:-1]
        end_offsets = torch.where(end_offsets_ > offsets[1:], offsets[1:], end_offsets_)
        start_offsets = start + offsets[:-1]
        indices_to_select: list[torch.Tensor] = []
        for i in range(end_offsets.size(0)):
            indices_to_select.append(
                torch.arange(start_offsets[i].item(), end_offsets[i].item())
            )
        output_ref = torch.index_select(x_values, 0, torch.cat(indices_to_select))
        new_lengths = end_offsets - start_offsets
        new_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
        return output_ref, new_offsets

    time_ref, output = benchmark_torch_function(
        jagged_slice_ref, (values, offsets, start, slice_length)
    )

    logging.info(f"jagged_slice forward time: {time * 1e3} ms, ref {time_ref * 1e3} ms")

    if export_trace:

        # pyre-fixme[53]: Captured variable `values` is not annotated.
        # pyre-fixme[53]: Captured variable `lengths` is not annotated.
        # pyre-fixme[53]: Captured variable `start` is not annotated.
        def fn() -> tuple[torch.Tensor, torch.Tensor]:
            return torch.ops.fbgemm.jagged_slice(values, lengths, start, slice_length)

        num_trace_warmup = 100
        num_active = 5

        for _ in range(num_trace_warmup):
            fn()

        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                prof.step()
    else:
        profiler = profile(
            activities=[
                # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
                torch.profiler.ProfilerActivity.CPU,
                # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=200,
                warmup=100,
                active=100,
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
        )

        profiler.start()
        for _ in range(500):
            torch.ops.fbgemm.jagged_slice(values, lengths, start, slice_length)
            profiler.step()
        profiler.stop()

        logging.info(
            "\n"
            + profiler.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=10
            )
        )

        flops = sum(e.flops for e in profiler.events())
        logging.info(f"Total Compute: {flops / 1e9} gflops")


@cli.command()
@click.option("--batch-size", type=int, default=1024)
@click.option("--num-of-features", type=int, default=256)
@click.option("--num-of-tensors", type=int, default=4)
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cuda")
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="permute_pooled_embs_trace_{ospid}.json",
)
@click.option(
    "--trace-url-multi",
    type=str,
    default="permute_multi_embedding_trace_{ospid}.json",
    help="Trace file URL for the permute_multi_embedding operation.",
)
def permute_pooled_embs_bench(
    num_of_features: int,
    num_of_tensors: int,
    batch_size: int,
    device: str,
    manual_seed: bool,
    export_trace: bool,
    trace_url: str,
    trace_url_multi: str,
) -> None:
    # --- Input validation (ported from tritonbench operator for parity) ---
    # The CUDA kernel uses PackedTensorAccessor32 with int32 indexing.
    # Worst-case feature dim is 2 << 10 = 2048.
    _INT32_MAX = 2**31 - 1
    total_features = num_of_features * num_of_tensors
    max_feat_dim = 2 << 10  # 2048
    max_total_dim = total_features * max_feat_dim
    if batch_size * max_total_dim > _INT32_MAX:
        raise ValueError(
            f"Potential int32 overflow: worst-case values numel = "
            f"batch_size * total_features * max_feat_dim = "
            f"{batch_size} * {total_features} * {max_feat_dim} = "
            f"{batch_size * total_features * max_feat_dim}, "
            f"exceeds int32 max ({_INT32_MAX}). "
            f"Reduce --batch-size ({batch_size}), --num-of-features "
            f"({num_of_features}), or --num-of-tensors ({num_of_tensors})."
        )
    if total_features <= 0:
        raise ValueError(
            f"num_of_features * num_of_tensors must be > 0, got "
            f"{num_of_features} * {num_of_tensors} = {total_features}."
        )

    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(1337)
        random.seed(1337)

    in_lengths: list[list[int]] = []
    out_lengths: list[list[int]] = []
    permute_list: list[list[int]] = []
    i = 0
    for in_tensor in range(num_of_tensors):
        lengths: list[int] = []
        for _ in range(num_of_features):
            lengths.append(2 << random.randint(3, 10))
            permute_list.append([in_tensor, i, sum(lengths[:-1]), 0, lengths[-1], 0])
            i += 1
        in_lengths.append(lengths)
    offsets: list[int] = [0]
    for permute in permute_list:
        offsets.append(offsets[-1] + permute[4])
    random.shuffle(permute_list)
    inv_offsets: list[int] = [0]
    permutes: list[int] = []
    for i, permute in enumerate(permute_list):
        permutes.append(permute[1])
        inv_offsets.append(inv_offsets[-1] + permute[4])
        permute[1] = i // num_of_features
        if i % num_of_features == 0:
            out_lengths.append([])
        permute[3] = sum(out_lengths[-1])
        out_lengths[-1].append(permute[4])
    inv_permutes: list[int] = [0] * len(permutes)
    for i, p in enumerate(permutes):
        inv_permutes[p] = i

    # Flatten per-tensor length lists to summed per-tensor dims.
    in_lengths_flat: list[int] = [sum(lens) for lens in in_lengths]
    out_lengths_flat: list[int] = [sum(lens) for lens in out_lengths]
    in_shape = torch.tensor(
        in_lengths_flat, dtype=torch.int32, device=torch.device(device)
    )
    out_shape = torch.tensor(
        out_lengths_flat, dtype=torch.int32, device=torch.device(device)
    )
    permutes_tensor = torch.tensor(
        permute_list, dtype=torch.int32, device=torch.device(device)
    )

    values = torch.rand((batch_size, offsets[-1]), device=torch.device(device))
    offsets_t = torch.tensor(offsets, device=torch.device(device))
    permutes_t = torch.tensor(permutes, device=torch.device(device))
    inv_offsets_t = torch.tensor(inv_offsets, device=torch.device(device))
    inv_permutes_t = torch.tensor(inv_permutes, device=torch.device(device))

    m_values = [
        torch.empty([batch_size, length], device=torch.device(device))
        for length in in_lengths_flat
    ]
    for i, v in enumerate(torch.split(values, in_lengths_flat, dim=1)):
        m_values[i].copy_(v)

    time_ref, output_ref = benchmark_torch_function(
        torch.ops.fbgemm.permute_pooled_embs_auto_grad,
        (
            values,
            offsets_t,
            permutes_t,
            inv_offsets_t,
            inv_permutes_t,
        ),
        num_warmups=20,
        iters=100,
    )

    time, output = benchmark_torch_function(
        torch.ops.fbgemm.permute_multi_embedding,
        (
            m_values,
            permutes_tensor,
            in_shape,
            out_shape,
            out_lengths_flat,
        ),
        num_warmups=20,
        iters=100,
    )

    logging.info(
        f"size: {batch_size} x {offsets_t[-1]}; "
        "permute_multi_embedding: %.3g ms; permute_pooled_embs: %.3g ms; delta: %.1f%%"
        % (time * 1e3, time_ref * 1e3, (time - time_ref) / time_ref * 100),
    )

    for i, out in enumerate(output_ref.split(out_lengths_flat, dim=1)):
        assert torch.allclose(out, output[i])

    if export_trace:
        is_cuda = device == "cuda"

        # pyre-fixme[53]: Captured variable `values` is not annotated.
        # pyre-fixme[53]: Captured variable `offsets_t` is not annotated.
        # pyre-fixme[53]: Captured variable `permutes_t` is not annotated.
        # pyre-fixme[53]: Captured variable `inv_offsets_t` is not annotated.
        # pyre-fixme[53]: Captured variable `inv_permutes_t` is not annotated.
        def fn() -> torch.Tensor:
            return torch.ops.fbgemm.permute_pooled_embs_auto_grad(
                values,
                offsets_t,
                permutes_t,
                inv_offsets_t,
                inv_permutes_t,
            )

        num_trace_warmup = 100
        num_active = 5

        for _ in range(num_trace_warmup):
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)

        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()

        # --- Trace permute_multi_embedding ---
        # pyre-fixme[53]: Captured variable `m_values` is not annotated.
        # pyre-fixme[53]: Captured variable `permutes_tensor` is not annotated.
        # pyre-fixme[53]: Captured variable `in_shape` is not annotated.
        # pyre-fixme[53]: Captured variable `out_shape` is not annotated.
        # pyre-fixme[53]: Captured variable `out_lengths_flat` is not annotated.
        def fn_multi() -> list:  # pyre-fixme[24]
            return torch.ops.fbgemm.permute_multi_embedding(
                m_values,
                permutes_tensor,
                in_shape,
                out_shape,
                out_lengths_flat,
            )

        for _ in range(num_trace_warmup):
            fn_multi()
            if is_cuda:
                torch.cuda.synchronize(device)

        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url_multi.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn_multi()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()


@cli.command()
@click.option("--num-elements", type=int, default=100000)
@click.option("--num-unique-indices", type=int, default=1000)
@click.option("--weight-dim", type=int, default=64)
@click.option("--num-iterations", type=int, default=10)
@click.option("--num-warmup", type=int, default=5)
@click.option(
    "--manual-seed/--skip-manual-seed",
    default=False,
    help="Use manual seed for reproduction.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"]),
    default="cuda",
    help="Device to run the benchmark on. Default is cuda.",
)
@click.option(
    "--export-trace",
    is_flag=True,
    default=False,
    help="Enable export of trace for profiling.",
)
@click.option(
    "--trace-url",
    type=str,
    default="jagged_acc_weights_and_counts_trace_{ospid}.json",
)
def jagged_acc_weights_and_counts_bench(
    num_elements: int,
    num_unique_indices: int,
    weight_dim: int,
    num_iterations: int,
    num_warmup: int,
    manual_seed: bool,
    device: str,
    export_trace: bool,
    trace_url: str,
) -> None:
    """Performance comparison benchmark for jagged_acc_weights_and_counts."""
    # set manual seed for reproducibility
    if manual_seed:
        torch.manual_seed(42)
        random.seed(42)

    logging.info("######## Jagged Accumulate Weights and Counts Performance ########")

    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA requested but not available.")

    is_cuda = device == "cuda"

    # 1D test
    weights_1d = torch.randn(num_elements, device=device)
    reverse_indices = torch.randint(
        0, num_unique_indices, (num_elements,), dtype=torch.int64, device=device
    )

    # Warm up
    for _ in range(num_warmup):
        _ = torch.ops.fbgemm.jagged_acc_weights_and_counts(
            weights_1d, reverse_indices, num_unique_indices
        )
    if is_cuda:
        torch.cuda.synchronize()

    if is_cuda:
        # Time our optimized version using CUDA events
        start_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)
        ]
        end_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)
        ]

        result_optimized = None
        for i in range(num_iterations):
            start_events[i].record()
            result_optimized = torch.ops.fbgemm.jagged_acc_weights_and_counts(
                weights_1d, reverse_indices, num_unique_indices
            )
            end_events[i].record()

        torch.cuda.synchronize()
        optimized_times = [
            start_events[i].elapsed_time(end_events[i]) for i in range(num_iterations)
        ]

        # Time reference version
        for i in range(num_iterations):
            start_events[i].record()
            reference = torch.zeros((num_unique_indices, 2), device=device)
            weights_float = weights_1d.float()
            counts = torch.ones_like(weights_float)
            reference[:, 0].scatter_add_(0, reverse_indices, weights_float)
            reference[:, 1].scatter_add_(0, reverse_indices, counts)
            end_events[i].record()

        torch.cuda.synchronize()
        reference_times = [
            start_events[i].elapsed_time(end_events[i]) for i in range(num_iterations)
        ]
    else:
        # CPU timing using benchmark_torch_function
        time_optimized, result_optimized = benchmark_torch_function(
            torch.ops.fbgemm.jagged_acc_weights_and_counts,
            (weights_1d, reverse_indices, num_unique_indices),
            iters=num_iterations,
        )
        optimized_times = [time_optimized * 1e3]  # convert to ms

        # pyre-fixme[53]: Captured variable `weights_1d` is not annotated.
        # pyre-fixme[53]: Captured variable `reverse_indices` is not annotated.
        def _ref() -> torch.Tensor:
            ref = torch.zeros((num_unique_indices, 2), device=device)
            wf = weights_1d.float()
            c = torch.ones_like(wf)
            ref[:, 0].scatter_add_(0, reverse_indices, wf)
            ref[:, 1].scatter_add_(0, reverse_indices, c)
            return ref

        time_reference, _ = benchmark_torch_function(_ref, (), iters=num_iterations)
        reference_times = [time_reference * 1e3]

    # Verify correctness
    reference_final = torch.zeros((num_unique_indices, 2), device=device)
    weights_float = weights_1d.float()
    counts = torch.ones_like(weights_float)
    reference_final[:, 0].scatter_add_(0, reverse_indices, weights_float)
    reference_final[:, 1].scatter_add_(0, reverse_indices, counts)

    if result_optimized is not None:
        torch.testing.assert_close(
            result_optimized, reference_final, rtol=1e-4, atol=1e-5
        )

    # Log timing results
    avg_optimized = sum(optimized_times) / len(optimized_times)
    avg_reference = sum(reference_times) / len(reference_times)
    logging.info("1D Accumulation Performance:")
    logging.info(f"  Optimized kernel: {avg_optimized:.3f} ms")
    logging.info(f"  Reference (scatter_add): {avg_reference:.3f} ms")
    logging.info(f"  Speedup: {avg_reference / avg_optimized:.2f}x")
    logging.info("")

    if export_trace:

        # pyre-fixme[53]: Captured variable `weights_1d` is not annotated.
        # pyre-fixme[53]: Captured variable `reverse_indices` is not annotated.
        def fn() -> torch.Tensor:
            return torch.ops.fbgemm.jagged_acc_weights_and_counts(
                weights_1d, reverse_indices, num_unique_indices
            )

        num_trace_warmup = 100
        num_active = 5

        for _ in range(num_trace_warmup):
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)

        # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            # pyre-fixme[16]: Module `profiler` has no attribute `ProfilerActivity`.
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with profile(
            activities=activities,
            schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
            record_shapes=True,
            on_trace_ready=lambda p: p.export_chrome_trace(
                trace_url.format(ospid=os.getpid())
            ),
        ) as prof:
            for _ in range(num_active):
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                prof.step()


if __name__ == "__main__":
    cli()

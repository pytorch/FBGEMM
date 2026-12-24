# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

# fmt:skip
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import PoolingMode
from fbgemm_gpu.utils.loader import load_torch_module

try:
    # pyre-ignore
    from fbgemm_gpu import open_source  # noqa: F401
except Exception:
    load_torch_module("//deeplearning/fbgemm/fbgemm_gpu:merge_pooled_embeddings")
    load_torch_module("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")

    if torch.version.hip:
        torch.ops.load_library(
            "//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_hip"
        )

    else:
        torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops")

    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:input_combine")

    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:merge_pooled_embeddings_cpu"
    )
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu/codegen:embedding_ops_cpu")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:input_combine_cpu")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu/codegen:index_select_ops")
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_pooled_embedding_ops_split_cpu"
    )
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:permute_multi_embedding_ops_cpu"
    )


import torch.utils._pytree as pytree
from torch import SymInt, Tensor
from torch.fx.experimental.symbolic_shapes import guard_or_true

if hasattr(torch.library, "register_fake"):
    # pyre-ignore[9]
    impl_abstract = torch.library.register_fake
elif hasattr(torch.library, "impl_abstract"):
    impl_abstract = torch.library.impl_abstract
else:
    # pyre-ignore
    def impl_abstract(
        schema: str,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        # no-op
        # pyre-ignore
        def wrapper(f: Callable[..., Any]) -> Callable[..., Any]:
            return f

        return wrapper


def permute_2D_sparse_data_input1D_meta(
    permute: Tensor,
    lengths: Tensor,
    values: Tensor,
    stride: int,
    weights: Tensor | None = None,
    permuted_lengths_sum: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    torch._check(
        lengths.dim() == 1, lambda: f"expected lengths.dim() == 1, got {lengths.dim()}"
    )
    T = permute.numel()
    B = stride
    indices = values
    permuted_lengths = lengths.new_empty([T * B])
    permuted_indices_size = 0
    if permuted_lengths_sum is not None:
        permuted_indices_size = permuted_lengths_sum
    else:
        ctx = torch.library.get_ctx()
        permuted_indices_size = ctx.new_dynamic_size()
    # pyre-fixme
    permuted_indices = indices.new_empty(permuted_indices_size)
    permuted_weights = None
    if weights is not None:
        # pyre-fixme
        permuted_weights = weights.new_empty(permuted_indices_size)
    return permuted_lengths, permuted_indices, permuted_weights


# pyre-ignore
def permute_2D_sparse_data_input1D_setup_context(ctx, inputs, output):
    permute, lengths, values, stride, weights, permuted_lengths_sum = inputs
    permuted_lengths, permuted_values, permuted_weights = output
    ctx.permute = permute
    ctx.permuted_lengths = permuted_lengths
    ctx.stride = stride


def permute_2D_sparse_data_input1D_backward(
    ctx,  # pyre-ignore
    grad_lengths: torch.Tensor,
    grad_values: torch.Tensor,
    grad_weights: torch.Tensor,
) -> tuple[None, Tensor, Tensor, None, Tensor, None]:
    inv_permute = torch.ops.fbgemm.invert_permute(ctx.permute)
    permuted_grad_lengths, permuted_grad_values, permuted_grad_weights = (
        torch.ops.fbgemm.permute_2D_sparse_data_input1D(
            inv_permute,
            ctx.permuted_lengths,
            grad_values,
            ctx.stride,
            grad_weights,
            None,
        )
    )
    return (
        None,
        permuted_grad_lengths,
        permuted_grad_values,
        None,
        permuted_grad_weights,
        None,
    )


def permute_2D_sparse_data_meta(
    permute: Tensor,
    lengths: Tensor,
    values: Tensor,
    weights: Tensor | None = None,
    permuted_lengths_sum: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    # Functional (allocating) entry point; delegates to the shared
    # implementation with no pre-allocated output buffers.
    return permute_2D_sparse_preallocated_out_meta(
        permute, lengths, values, weights, permuted_lengths_sum
    )


def permute_2D_sparse_preallocated_out_meta(
    permute: Tensor,
    lengths: Tensor,
    values: Tensor,
    weights: Tensor | None = None,
    permuted_lengths_sum: int | None = None,
    permuted_lengths_out: Tensor | None = None,
    permuted_indices_out: Tensor | None = None,
    permuted_weights_out: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    torch._check(
        lengths.dim() == 2, lambda: f"expected lengths.dim() == 2, got {lengths.dim()}"
    )
    T = permute.numel()
    B = lengths.size(1)
    indices = values
    permuted_lengths = (
        permuted_lengths_out
        if permuted_lengths_out is not None
        else lengths.new_empty([T, B])
    )
    permuted_indices_size = 0
    if permuted_lengths_sum is not None:
        permuted_indices_size = permuted_lengths_sum
    else:
        ctx = torch.library.get_ctx()
        permuted_indices_size = ctx.new_dynamic_size()
    # pyre-fixme
    permuted_indices = (
        permuted_indices_out
        if permuted_indices_out is not None
        else indices.new_empty(permuted_indices_size)
    )
    permuted_weights = None
    if weights is not None:
        # pyre-fixme
        permuted_weights = (
            permuted_weights_out
            if permuted_weights_out is not None
            else weights.new_empty(permuted_indices_size)
        )
    return permuted_lengths, permuted_indices, permuted_weights


def permute_2D_sparse_preallocated_out_functionalize(
    ctx: Any,
    permute: Tensor,
    lengths: Tensor,
    values: Tensor,
    weights: Tensor | None = None,
    permuted_lengths_sum: int | None = None,
    permuted_lengths_out: Tensor | None = None,
    permuted_indices_out: Tensor | None = None,
    permuted_weights_out: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    inputs = ctx.unwrap_tensors((permute, lengths, values, weights))
    outputs = (permuted_lengths_out, permuted_indices_out, permuted_weights_out)
    unwrapped_outputs = ctx.unwrap_tensors(outputs)
    with ctx.redispatch_to_next():
        results = torch.ops.fbgemm.permute_2D_sparse_data(*inputs, permuted_lengths_sum)
        # The native GPU empty-dimension path returns fresh clones without
        # updating the supplied buffers.
        if inputs[2].is_cuda and (inputs[0].numel() == 0 or inputs[1].size(1) == 0):
            return ctx.wrap_tensors(results)
        updates = []
        for output, result in zip(unwrapped_outputs, results):
            if output is None or result is None:
                updates.append(result)
                continue
            torch._check(result.numel() <= output.numel())
            torch._check(result.dtype == output.dtype)
            update = torch.ops.aten.slice_scatter.default(
                output.reshape(-1),
                result.reshape(-1).to(output.device),
                0,
                0,
                result.numel(),
            ).reshape(output.shape)
            updates.append(update)
    wrapped_results = ctx.wrap_tensors(updates)
    returned = []
    for output, update, wrapped in zip(outputs, updates, wrapped_results):
        if output is not None and update is not None:
            ctx.replace(output, update)
            ctx.commit_update(output)
            ctx.sync(output)
            returned.append(output)
        else:
            returned.append(wrapped)
    return returned[0], returned[1], returned[2]


def permute_2D_sparse_preallocated_out_functionalize_cpp(
    *args: Any, **kwargs: Any
) -> tuple[Tensor, Tensor, Tensor | None]:
    from torch._subclasses.functional_tensor import CppFunctionalizeAPI

    return permute_2D_sparse_preallocated_out_functionalize(
        CppFunctionalizeAPI(), *args, **kwargs
    )


def invert_permute_abstract(permute: Tensor) -> Tensor:
    return torch.empty_like(permute)


def jagged_1d_to_truncated_values_meta(
    values: Tensor,
    lengths: Tensor,
    max_truncated_length: int,
) -> Tensor:
    torch._check(values.dim() == 1)
    torch._check(lengths.dim() == 1)
    torch._check(values.device.type == "cpu")
    torch._check(lengths.device.type == "cpu")
    output_size = torch.library.get_ctx().new_dynamic_size()
    return values.new_empty([output_size])


def jagged_unique_indices_meta(
    hash_size_cumsum: Tensor,
    hash_size_offsets: Tensor,
    offsets: Tensor,
    indices: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    torch._check(hash_size_cumsum.dim() == 1)
    torch._check(hash_size_offsets.dim() == 1)
    torch._check(offsets.dim() == 1)
    torch._check(indices.dim() == 1)
    torch._check(hash_size_cumsum.dtype == indices.dtype)
    torch._check(hash_size_cumsum.numel() >= 2)
    torch._check(offsets.numel() >= 1)
    torch._check(indices.device.type == "cuda")
    unique_size = torch.library.get_ctx().new_dynamic_size()
    return (
        offsets.new_empty([offsets.numel() - 1]),
        offsets.new_empty(offsets.shape),
        indices.new_empty([unique_size]),
        indices.new_empty(indices.shape, dtype=torch.int64),
    )


def jagged_acc_weights_and_counts_meta(
    weights: Tensor,
    reverse_indices: Tensor,
    num_unique_indices: int,
) -> Tensor:
    torch._check(weights.dim() == 1)
    torch._check(reverse_indices.dim() == 1)
    torch._check(weights.numel() == reverse_indices.numel())
    torch._check(weights.device == reverse_indices.device)
    return weights.new_empty([num_unique_indices, 2], dtype=torch.float32)


def jagged_hash_size_cumsum_meta(
    offsets: Tensor,
    indices: Tensor,
    batch_size: int,
) -> tuple[Tensor, Tensor]:
    torch._check(batch_size > 0)
    torch._check(offsets.dim() == 1)
    torch._check(indices.dim() == 1)
    num_tables = (offsets.size(0) - 1) // batch_size
    torch._check(num_tables > 0)
    return (
        offsets.new_empty([num_tables + 1]),
        offsets.new_empty([num_tables + 1]),
    )


def get_source_mask_meta(
    num_sources: Tensor, num_targets: Tensor, output_size: int | None = None
) -> Tensor:
    if output_size is None:
        ctx = torch.library.get_ctx()
        # pyrefly: ignore [bad-assignment]
        output_size = ctx.new_dynamic_size()
    # pyrefly: ignore [no-matching-overload]
    return torch.empty([output_size], dtype=torch.bool)


def get_source_mask(
    num_sources: Tensor, num_targets: Tensor, output_size: int | None = None
) -> Tensor:
    """
    Generate a boolean mask indicating which elements are from sources vs targets.

    This is a Python wrapper that computes output_size when not provided,
    enabling the operation to work with meta tensors for compilation.

    Args:
        num_sources: 1D tensor of source counts per batch element
        num_targets: 1D tensor of target counts per batch element
        output_size: Optional pre-computed output size.

    Returns:
        A 1D boolean tensor where True indicates source elements and False
        indicates target elements

    Example:
        >>> num_sources = torch.tensor([2, 3])
        >>> num_targets = torch.tensor([1, 2])
        >>> get_source_mask(num_sources, num_targets)
        tensor([True, True, False, True, True, True, False, False])
    """
    # Compute output_size if not provided and tensors are regular (not meta/fake)
    if output_size is None:
        combined = num_sources + num_targets
        output_size = int(combined.sum().item())

    return torch.ops.fbgemm.get_source_mask(num_sources, num_targets, output_size)


def repeat_arange_meta(lengths: Tensor) -> Tensor:
    """Meta implementation for repeat_arange."""
    # Output size is data-dependent (sum of lengths).
    # For FakeTensors (used in torch.compile), we use dynamic sizing.
    # For actual meta tensors, we cannot determine the size so return empty.
    if lengths.device.type == "meta":
        # Actual meta tensors: return a zero-sized tensor as placeholder
        # since we cannot compute the data-dependent output size
        return torch.empty([0], dtype=lengths.dtype, device=lengths.device)
    else:
        # FakeTensor context: use dynamic sizing for proper shape tracking
        ctx = torch.library.get_ctx()
        output_size = ctx.new_dynamic_size()
        # Explicit non-negative bound for the data-dependent output size.
        torch._check(output_size >= 0)
        return torch.empty([output_size], dtype=lengths.dtype, device=lengths.device)


def repeat_arange(lengths: Tensor) -> Tensor:
    """
    Creates a concatenated tensor of aranges based on a lengths tensor.

    This is a high-performance CUDA kernel that replaces the inefficient PyTorch
    implementation which uses 4+ separate kernels (cumsum, arange, repeat_interleave, sub).

    Args:
        lengths: 1D tensor of lengths for each arange sequence

    Returns:
        A 1D tensor containing concatenated arange sequences

    Example:
        >>> lengths = torch.tensor([3, 5, 2])
        >>> repeat_arange(lengths)
        tensor([0, 1, 2, 0, 1, 2, 3, 4, 0, 1])

    Performance:
        - PyTorch implementation: 4+ kernel launches + intermediate allocations
        - CUDA implementation: 1 fused kernel, no intermediate allocations
        - Typical speedup: 3-5x on realistic workloads
    """
    return torch.ops.fbgemm.repeat_arange(lengths)


# pyre-ignore
def permute_2D_sparse_data_setup_context(ctx, inputs, output):
    permute, lengths, values, weights, permuted_lengths_sum = inputs
    permuted_lengths, permuted_values, permuted_weights = output
    ctx.permute = permute
    ctx.permuted_lengths = permuted_lengths


# pyre-ignore
def permute_2D_sparse_data_backward(ctx, grad_lengths, grad_values, grad_weights):
    inv_permute = torch.ops.fbgemm.invert_permute(ctx.permute)
    permuted_grad_lengths, permuted_grad_values, permuted_grad_weights = (
        torch.ops.fbgemm.permute_2D_sparse_data(
            inv_permute, ctx.permuted_lengths, grad_values, grad_weights
        )
    )
    return (
        None,
        permuted_grad_lengths,
        permuted_grad_values,
        permuted_grad_weights,
        None,
    )


def permute_1D_sparse_data_meta(
    permute: Tensor,
    lengths: Tensor,
    values: Tensor,
    weights: Tensor | None = None,
    permuted_lengths_sum: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    indices = values
    permuted_lengths_size = permute.numel()
    permuted_lengths = lengths.new_empty([permuted_lengths_size])
    permuted_indices_size = 0
    if permuted_lengths_sum is not None:
        permuted_indices_size = permuted_lengths_sum
    else:
        ctx = torch.library.get_ctx()
        permuted_indices_size = ctx.new_dynamic_size()
    # pyre-fixme
    permuted_indices = indices.new_empty(permuted_indices_size)
    permuted_weights = None
    if weights is not None:
        # Preserve trailing dimensions for N-D weights so the meta function
        # matches the concrete kernel's output shape (e.g. [total, W] for
        # 2D weights consumed by the vec kernel). Previously this always
        # returned a 1D tensor, which broke the faketensor opcheck on the
        # 2D-weights tests.
        permuted_weights = (
            weights.new_empty(permuted_indices_size)
            if weights.dim() <= 1
            else weights.new_empty([permuted_indices_size, *weights.shape[1:]])
        )
    return permuted_lengths, permuted_indices, permuted_weights


def masked_select_jagged_1d(
    values: Tensor, lengths: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    torch._check(values.dim() == 1)
    torch._check(lengths.dim() == 1)
    torch._check(values.device == lengths.device)
    torch._check(values.device == mask.device)

    s0 = torch.library.get_ctx().new_dynamic_size()
    masked_values = values.new_empty([s0])
    masked_lengths = torch.empty_like(lengths)
    return masked_values, masked_lengths


def tbe_input_combine_abstract(
    indices_list: list[Tensor],
    offsets_list: list[Tensor],
    per_sample_weights: list[Tensor],
    include_last_offsets: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    torch._check(len(indices_list) > 0)
    torch._check(len(indices_list) == len(offsets_list))
    torch._check(len(indices_list) == len(per_sample_weights))
    torch._check(len(indices_list) == include_last_offsets.numel())
    total_indices = 0
    need_weight = False
    for index, offset, weight in zip(indices_list, offsets_list, per_sample_weights):
        torch._check(index.dtype == torch.int or index.dtype == torch.long)
        torch._check(offset.dtype == torch.int or offset.dtype == torch.long)
        torch._check(index.dim() == 1)
        torch._check(offset.dim() == 1)
        torch._check(index.is_contiguous())
        torch._check(offset.is_contiguous())
        total_indices = total_indices + index.numel()
        if guard_or_true(weight.numel() > 0):
            torch._check(weight.dim() == 1)
            torch._check(weight.numel() == index.numel())
            torch._check(weight.is_contiguous())
            need_weight = True
    total_offsets = torch.library.get_ctx().new_dynamic_size()
    combined_indices = indices_list[0].new_empty([total_indices], dtype=torch.int)
    combined_offsets = offsets_list[0].new_empty([total_offsets], dtype=torch.int)
    if need_weight:
        combined_weights = per_sample_weights[0].new_empty(
            [total_indices], dtype=torch.float
        )
    else:
        combined_weights = torch.empty(0)
    return combined_indices, combined_offsets, combined_weights


def tbe_input_combine_with_length_abstract(
    indices_list: list[Tensor],
    offsets_list: list[Tensor],
    per_sample_weights: list[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    torch._check(len(indices_list) > 0)
    torch._check(len(indices_list) == len(offsets_list))
    torch._check(len(indices_list) == len(per_sample_weights))
    total_indices = 0
    total_offsets = 0
    need_weight = False
    for index, offset, weight in zip(indices_list, offsets_list, per_sample_weights):
        torch._check(index.dtype == torch.int or index.dtype == torch.long)
        torch._check(offset.dtype == torch.int or offset.dtype == torch.long)
        torch._check(index.dim() == 1)
        torch._check(offset.dim() == 1)
        torch._check(index.is_contiguous())
        torch._check(offset.is_contiguous())
        total_indices = total_indices + index.numel()
        total_offsets = total_offsets + offset.numel()
        if guard_or_true(weight.numel() > 0):
            torch._check(weight.dim() == 1)
            torch._check(weight.numel() == index.numel())
            torch._check(weight.is_contiguous())
            need_weight = True
    combined_indices = indices_list[0].new_empty([total_indices], dtype=torch.int)
    combined_offsets = offsets_list[0].new_empty([total_offsets], dtype=torch.int)
    if need_weight:
        combined_weights = per_sample_weights[0].new_empty(
            [total_indices], dtype=torch.float
        )
    else:
        combined_weights = torch.empty(0, device=indices_list[0].device)
    return combined_indices, combined_offsets, combined_weights


def jagged_index_select_2d_forward_v2_abstract(
    values: Tensor,
    indices: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    num_dense_output_rows: int | None = None,
) -> Tensor:
    torch._check(values.device == indices.device)
    torch._check(values.device == input_offsets.device)
    torch._check(values.device == output_offsets.device)
    torch._check(values.dim() == 2)
    dynamic_num_dense_output_rows = torch.library.get_ctx().new_dynamic_size()
    torch._check(dynamic_num_dense_output_rows >= 0)
    num_cols = values.size(1)
    return values.new_empty([dynamic_num_dense_output_rows, num_cols])


def jagged_index_add_2d_forward_v2_abstract(
    values: Tensor,
    indices: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    num_output_rows: int,
    num_dense_input_rows: int | None = None,
) -> Tensor:
    torch._check(values.device == indices.device)
    torch._check(values.device == input_offsets.device)
    torch._check(values.device == output_offsets.device)
    torch._check(values.dim() == 2)
    num_cols = values.size(1)
    return values.new_empty([num_output_rows, num_cols])


def expand_into_jagged_permute_meta(
    permute: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    output_size: tuple[int, ...],
) -> Tensor:
    torch._check(permute.numel() > 0, lambda: "expected {permute.numel} > 0")
    torch._check(
        permute.numel() == input_offsets.numel() - 1,
        lambda: f"expected {permute.numel()} == {input_offsets.numel()} - 1",
    )
    torch._check(
        permute.numel() == output_offsets.numel() - 1,
        lambda: f"expected {permute.numel()} == {output_offsets.numel()} - 1",
    )
    output_permute = input_offsets.new_empty(output_size)
    return output_permute


def check_all_same_device(*tensors: Tensor | None) -> None:
    # pyre-ignore[9]
    tensors, _ = pytree.tree_flatten(tensors)
    if len(tensors) == 0:
        return
    if all(t.device.type in ["cpu", "meta"] for t in tensors if t is not None):
        return
    first_tensor: Tensor | None = None
    for tensor in tensors:
        if tensor is None:
            continue
        if first_tensor is None:
            first_tensor = tensor
        torch._check(tensor.device == first_tensor.device)


def direct_mapped_lxu_cache_lookup_meta(
    linear_cache_indices: Tensor,
    lxu_cache_state: Tensor,
    invalid_index: int = -1,
    gather_cache_stats: bool = False,
    uvm_cache_stats: Tensor | None = None,
) -> Tensor:
    check_all_same_device(linear_cache_indices, lxu_cache_state, uvm_cache_stats)
    if gather_cache_stats and linear_cache_indices.device.type != "cpu":
        torch._check(uvm_cache_stats is not None)
    return torch.empty_like(linear_cache_indices, dtype=torch.int32)


def pruned_hashmap_lookup_meta(
    indices: Tensor,
    offsets: Tensor,
    hash_table: Tensor,
    hash_table_offsets: Tensor,
) -> Tensor:
    check_all_same_device(indices, offsets, hash_table, hash_table_offsets)
    return torch.empty_like(indices)


def initialize_nan_shared_mem_meta(device_index: int) -> None:
    # Shared-memory poisoning has no effect on symbolic tensor metadata.
    return None


def pruned_array_lookup_meta(
    indices: Tensor,
    offsets: Tensor,
    index_remappings: Tensor,
    index_remappings_offsets: Tensor,
) -> Tensor:
    check_all_same_device(indices, offsets, index_remappings, index_remappings_offsets)
    return indices.new_empty(indices.shape)


def int_nbit_split_embedding_codegen_lookup_function_meta(
    dev_weights: torch.Tensor,
    uvm_weights: torch.Tensor,
    weights_placements: torch.Tensor,
    weights_offsets: torch.Tensor,
    weights_tys: torch.Tensor,
    D_offsets: torch.Tensor,
    total_D: int,
    max_int2_D: int,
    max_int4_D: int,
    max_int8_D: int,
    max_float16_D: int,
    max_float32_D: int,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    pooling_mode: int,
    indice_weights: torch.Tensor | None = None,
    output_dtype_int: int = 1,
    lxu_cache_weights: torch.Tensor | None = None,
    lxu_cache_locations: torch.Tensor | None = None,
    row_alignment: int | None = None,
    max_float8_D: int | None = None,
    fp8_exponent_bits: int | None = None,
    fp8_exponent_bias: int | None = None,
) -> Tensor:
    check_all_same_device(
        dev_weights,
        uvm_weights,
        weights_placements,
        weights_offsets,
        weights_tys,
        D_offsets,
        indices,
        offsets,
        indice_weights,
    )
    output_dtype = SparseType.from_int(output_dtype_int).as_dtype()
    kINT8QparamsBytes = 8

    if pooling_mode == PoolingMode.NONE:
        kINT8QparamsBytes = 4
        D = max(
            [
                max_int2_D,
                max_int4_D,
                max_int8_D,
                max_float16_D,
                max_float32_D,
                max_float8_D if max_float8_D is not None else 0,
            ]
        )
        total_L = indices.numel()
        T = weights_offsets.numel()
        torch._check(D > 0)
        adjusted_D = D
        if SparseType.from_int(output_dtype_int) == SparseType.INT8:
            adjusted_D += kINT8QparamsBytes
        output = dev_weights.new_empty([total_L, adjusted_D], dtype=output_dtype)
        return output

    T = D_offsets.numel() - 1
    torch._check(T > 0)
    torch._check(total_D > 0)
    B = (offsets.size(0) - 1) // T
    total_adjusted_D = total_D
    if SparseType.from_int(output_dtype_int) == SparseType.INT8:
        total_adjusted_D += T * kINT8QparamsBytes
    output = dev_weights.new_empty([B, total_adjusted_D], dtype=output_dtype)
    return output


def permute_sequence_embeddings_abstract(
    permute: Tensor, lengths: Tensor, embeddings: Tensor
) -> tuple[Tensor, Tensor]:
    # The native compatibility entry point delegates to this same operator.
    permuted_lengths, permuted_embeddings, _ = permute_2D_sparse_data_meta(
        permute, lengths, embeddings
    )
    return permuted_lengths, permuted_embeddings


def bucketize_sparse_features_abstract(
    lengths: Tensor,
    indices: Tensor,
    bucketize_pos: bool,
    my_size: int,
    weights: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    torch._check(lengths.dtype == indices.dtype)
    torch._check(indices.dtype in (torch.int32, torch.int64))
    torch._check(lengths.device == indices.device)
    if lengths.device.type == "cuda":
        torch._check(
            lengths.numel() <= torch.iinfo(torch.int32).max,
            lambda: "lengths.numel() exceeds the supported range",
        )
    if weights is not None:
        if lengths.device.type == "cpu":
            torch._check(weights.device == lengths.device)
        torch._check(
            weights.dtype == torch.float32,
            lambda: "bucketize_sparse_features only supports float32 weights",
        )
    return (
        lengths.new_empty([lengths.numel() * my_size]),
        torch.empty_like(indices),
        torch.empty_like(weights) if weights is not None else None,
        torch.empty_like(indices) if bucketize_pos else None,
    )


def permute102_baddbmm_permute102_abstract(
    bias: Tensor, A: Tensor, B: Tensor
) -> Tensor:
    torch._check(A.dim() == 3)
    torch._check(B.dim() == 3)
    torch._check(A.size(1) == B.size(0))
    torch._check(A.size(2) == B.size(1))
    torch._check(bias.size(0) == B.size(0))
    torch._check(bias.size(1) == B.size(2))
    if A.device.type == "cpu":
        # The CPU implementation permutes a contiguous baddbmm result.
        return A.new_empty([B.size(0), A.size(0), B.size(2)]).permute(1, 0, 2)
    return A.new_empty([A.size(0), B.size(0), B.size(2)])


def bottom_k_per_row_abstract(
    input: Tensor, k_offsets: Tensor, requires_unique: bool
) -> Tensor:
    torch._check(input.dtype == torch.int64)
    torch._check(k_offsets.dtype == torch.int64)
    torch._check(k_offsets.dim() == 1)
    # The offsets' values determine k or the flattened total output size.
    output_size = torch.library.get_ctx().new_dynamic_size()
    if k_offsets.numel() == 2:
        torch._check(
            input.dim() >= 2, lambda: "fixed-k input must have rank at least 2"
        )
        torch._check(
            input.size(0) > 0, lambda: "fixed-k input must have nonempty batches"
        )
        torch._check(
            input.size(-1) > 0, lambda: "fixed-k input must have nonempty rows"
        )
        rows_per_batch = input.numel() // input.size(-1) // input.size(0)
        return input.new_empty([input.size(0), rows_per_batch, output_size])
    return input.new_empty([output_size])


def block_bucketize_sparse_features_meta(
    lengths: torch.Tensor,
    indices: torch.Tensor,
    bucketize_pos: bool,
    sequence: bool,
    block_sizes: torch.Tensor,
    my_size: int,
    weights: torch.Tensor | None = None,
    batch_size_per_feature: torch.Tensor | None = None,
    max_B: int = -1,
    block_bucketize_pos: torch.Tensor | None = None,
    keep_orig_idx: bool = False,
    total_num_blocks: torch.Tensor | None = None,
    keep_orig_idx_per_feature: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    # Output: lengths, indices, weights", pos?, unbucketize_permute?
    num_buckets = my_size
    num_features = lengths.size(0)
    num_values = indices.size(0)
    return (
        lengths.new_empty([num_buckets * num_features]),
        indices.new_empty([num_values]),
        weights.new_empty(weights.shape) if weights is not None else None,
        indices.new_empty([num_values]) if bucketize_pos else None,
        # The real CPU/CUDA kernels only return unbucketize_permute when
        # `sequence` is set; otherwise the output is None. Match that so the
        # FakeTensor opcheck variant no longer sees a Tensor-vs-None mismatch.
        # See T191384137.
        indices.new_empty([num_values]) if sequence else None,
    )


def block_bucketize_sparse_features_inference_meta(
    lengths: torch.Tensor,
    indices: torch.Tensor,
    bucketize_pos: bool,
    sequence: bool,
    block_sizes: torch.Tensor,
    my_size: int,
    weights: torch.Tensor | None = None,
    batch_size_per_feature: torch.Tensor | None = None,
    max_B: int = -1,
    block_bucketize_pos: torch.Tensor | None = None,
    return_bucket_mapping: bool = False,
    keep_orig_idx: bool = False,
    total_num_blocks: torch.Tensor | None = None,
    keep_orig_idx_per_feature: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    # Output: lengths, indices, weights, pos?, unbucketize_permute?, bucket_mapping?
    num_buckets = my_size
    num_features = lengths.size(0)
    num_values = indices.size(0)
    return (
        lengths.new_empty([num_buckets * num_features]),
        indices.new_empty([num_values]),
        weights.new_empty(weights.shape) if weights is not None else None,
        indices.new_empty([num_values]) if bucketize_pos else None,
        # The real CPU/CUDA inference kernels only return unbucketize_permute
        # when `sequence` is set (sparse_block_bucketize_features.cu:956); match
        # that so the FakeTensor opcheck variant no longer sees a Tensor-vs-None
        # mismatch. See T191384137.
        indices.new_empty([num_values]) if sequence else None,
        indices.new_empty([num_values]) if return_bucket_mapping else None,
    )


def block_bucketize_sparse_features_2d_weights_meta(
    lengths: torch.Tensor,
    indices: torch.Tensor,
    bucketize_pos: bool,
    sequence: bool,
    block_sizes: torch.Tensor,
    my_size: int,
    weights: torch.Tensor,
    weights_dim: int = 1,
    batch_size_per_feature: torch.Tensor | None = None,
    max_B: int = -1,
    block_bucketize_pos: torch.Tensor | None = None,
    keep_orig_idx: bool = False,
    total_num_blocks: torch.Tensor | None = None,
    keep_orig_idx_per_feature: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    # Output: lengths, indices, weights", pos?, unbucketize_permute?
    num_buckets = my_size
    num_features = lengths.size(0)
    num_values = indices.size(0)
    return (
        lengths.new_empty([num_buckets * num_features]),
        indices.new_empty([num_values]),
        weights.new_empty([num_values, weights_dim]),
        indices.new_empty([num_values]) if bucketize_pos else None,
        # Match the real kernel: unbucketize_permute is only returned when
        # `sequence` is set (sparse_block_bucketize_features.cu:956). T191384137.
        indices.new_empty([num_values]) if sequence else None,
    )


def populate_bucketized_permute_meta(
    lengths: torch.Tensor,
    bucketized_lengths: torch.Tensor,
    bucket_mapping: torch.Tensor,
) -> torch.Tensor:
    # The real CPU/CUDA kernels return native_empty_like(bucket_mapping), i.e. an
    # output with the same shape/dtype as bucket_mapping
    # (sparse_ops_cpu.cpp:1117). Without this meta, the op has no abstract impl
    # and all of its FakeTensor / aot_dispatch opcheck variants fail. T191384137.
    return torch.empty_like(bucket_mapping)


def merge_pooled_embeddings(
    pooled_embeddings: list[torch.Tensor],
    uncat_dim_size: int,
    target_device: torch.device,
    cat_dim: int = 1,
) -> torch.Tensor:
    if len(pooled_embeddings) == 0:
        return torch.empty([], device=target_device)
    torch._check(cat_dim >= 0)
    torch._check(cat_dim <= 1)
    total_cat_dim_size = 0
    for e in pooled_embeddings:
        torch._check(e.dim() == 2)
        torch._check(e.size(1 - cat_dim) == uncat_dim_size)
        total_cat_dim_size += e.size(cat_dim)
    torch._check(total_cat_dim_size >= 0)
    e = pooled_embeddings[0]
    if cat_dim == 0:
        return e.new_empty(
            [total_cat_dim_size, e.size(1)],
            device=target_device,
        )

    return e.new_empty(
        [e.size(0), total_cat_dim_size],
        device=target_device,
    )


def permute_sparse_features_abstract(
    permute: Tensor, lengths: Tensor, indices: Tensor, weights: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor | None]:
    torch._check(lengths.dtype == indices.dtype)
    torch._check(permute.device == lengths.device)
    torch._check(permute.device == indices.device)
    if weights is not None:
        torch._check(permute.device == weights.device)
    num_output_features = permute.numel()
    B = lengths.size(1)
    permuted_lengths = lengths.new_empty(num_output_features, B)
    output_size = torch.library.get_ctx().new_dynamic_size()
    # pyre-fixme[6]: In call `torch._C.TensorBase.new_empty`, for 1st positional argument,
    # expected `Sequence[int | types.SymInt]` but got `int | torch.SymInt`
    permuted_indices = indices.new_empty(output_size)
    permuted_weights = None
    if weights is not None:
        # pyre-fixme[6]: In call `torch._C.TensorBase.new_empty`, for 1st positional argument,
        # expected `Sequence[int | types.SymInt]` but got `int | torch.SymInt`
        permuted_weights = weights.new_empty(output_size)
    return (permuted_lengths, permuted_indices, permuted_weights)


def segment_sum_csr_abstract(
    batch_size: int, csr_seg: Tensor, values: Tensor
) -> Tensor:
    output_size = csr_seg.numel() - 1
    output = values.new_empty(output_size)
    return output


def dense_to_jagged_forward(
    dense: torch.Tensor,
    offsets: list[torch.Tensor],
    total_L: torch.SymInt | None = None,
) -> torch.Tensor:
    if total_L is None:
        total_L = torch.library.get_ctx().new_dynamic_size()
    torch._check(total_L >= 0)
    return dense.new_zeros(
        [total_L, dense.size()[-1]],
        dtype=dense.dtype,
        device=dense.device,
        layout=dense.layout,
    )


def dense_to_jagged(
    dense: torch.Tensor,
    offsets: list[torch.Tensor],
    total_L: torch.SymInt | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if total_L is None:
        total_L = torch.library.get_ctx().new_dynamic_size()
    return (dense_to_jagged_forward(dense, offsets, total_L), offsets)


def batch_index_select_dim0_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: list[int],
    input_rows: list[int],
    input_columns: list[int],
    permute_output_dim_0_1: bool,
) -> torch.Tensor:
    """
    This meta function is used to calculate the shape of output tensor
    from the original function `fbgemm::batch_index_select_dim0` without the actual data.
    """
    # input lists must have the same length
    torch._check(len(input_num_indices) == len(input_rows))
    torch._check(len(input_num_indices) == len(input_columns))

    if permute_output_dim_0_1 and len(input_num_indices) > 0:
        # All num_indices must be the same if permute_output_dim_0_1 is True
        for x in input_num_indices:
            torch._check(x == input_num_indices[0])

    size = sum([row * col for row, col in zip(input_rows, input_columns)])
    torch._check(inputs.size(0) == size)

    output_numel = 0
    for i, cols in enumerate(input_columns):
        output_numel += input_num_indices[i] * cols
    return inputs.new_empty([output_numel])


def batch_index_select_dim0_tensor_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: torch.Tensor,
    input_rows: torch.Tensor,
    input_columns: torch.Tensor,
    permute_output_dim_0_1: bool,
) -> torch.Tensor:
    torch._check(input_num_indices.size(0) == input_rows.size(0))
    torch._check(input_num_indices.size(0) == input_columns.size(0))
    output_numel = torch.library.get_ctx().new_dynamic_size()
    torch._check(output_numel >= 0)
    return inputs.new_empty([output_numel])


def batch_index_select_dim0_forward_cuda_impl_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: list[int],
    input_rows: list[int],
    input_columns: list[int],
    permute_output_dim_0_1: bool,
) -> list[torch.Tensor]:
    num_inputs = len(input_rows)
    torch._check(len(input_num_indices) == len(input_rows))
    torch._check(len(input_num_indices) == len(input_columns))

    output_numel = 0
    for i, cols in enumerate(input_columns):
        output_numel += input_num_indices[i] * cols

    output_offsets = (
        inputs.new_empty([0], dtype=torch.int64)
        if permute_output_dim_0_1
        else inputs.new_empty([num_inputs + 1], dtype=torch.int64)
    )

    if permute_output_dim_0_1:
        for i in range(num_inputs):
            torch._check(input_num_indices[0] == input_num_indices[i])

    return [
        inputs.new_empty([output_numel]),
        inputs.new_empty([num_inputs], dtype=torch.int64),
        inputs.new_empty([num_inputs + 1], dtype=torch.int64),
        inputs.new_empty([num_inputs + 1], dtype=torch.int32),  # D_offsets
        output_offsets,
        inputs.new_empty([num_inputs + 1], dtype=torch.int64),
        inputs.new_empty([4], dtype=torch.int64, device="cpu"),
    ]


def batch_index_select_dim0_tensor_forward_cuda_impl_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: torch.Tensor,
    input_rows: torch.Tensor,
    input_columns: torch.Tensor,
    permute_output_dim_0_1: bool,
) -> list[torch.Tensor]:
    num_inputs: int = input_rows.size(0)
    torch._check(input_num_indices.size(0) == input_rows.size(0))
    torch._check(input_num_indices.size(0) == input_columns.size(0))
    output_numel = torch.library.get_ctx().new_dynamic_size()
    if permute_output_dim_0_1:
        output_offsets = inputs.new_empty([0], dtype=torch.int64)
    else:
        output_offsets = inputs.new_empty([num_inputs + 1], dtype=torch.int64)

    return [
        inputs.new_empty([output_numel]),
        inputs.new_empty([num_inputs], dtype=torch.int64),
        inputs.new_empty([num_inputs + 1], dtype=torch.int64),
        inputs.new_empty([num_inputs + 1], dtype=torch.int32),  # D_offsets
        output_offsets,
        inputs.new_empty([num_inputs + 1], dtype=torch.int64),  # total_L_offsets
        inputs.new_empty([4], dtype=torch.int64, device="cpu"),
    ]


def batch_index_select_dim0_tensor_backward_cuda_impl_abstract(
    grad_output: torch.Tensor,
    dev_weights: torch.Tensor,
    weights_offsets: torch.Tensor,
    D_offsets: torch.Tensor,
    hash_size_cumsum: torch.Tensor,
    indices: torch.Tensor,
    max_segment_length_per_warp: int,
    grad_offsets: torch.Tensor,
    total_L_offsets: torch.Tensor,
    permute_output_dim_0_1: bool,
    saved_tensor: torch.Tensor,
) -> torch.Tensor:
    return grad_output.new_empty(dev_weights.shape)


def keyed_jagged_index_select_dim1_abstract(
    values: torch.Tensor,
    lengths: torch.Tensor,
    offsets: torch.Tensor,
    indices: torch.Tensor,
    batch_size: torch.SymInt,
    weights: torch.Tensor | None = None,
    selected_lengths_sum: torch.SymInt | None = None,
) -> list[torch.Tensor]:
    """
    This meta function is used to calculate the shape of output tensors
    from the original function `fbgemm::keyed_jagged_index_select_dim1` without the actual data.
    """
    # pyre-ignore
    num_batches = len(lengths) // batch_size
    # offsets = [0] + lengths.cumsum(0)
    torch._check(len(lengths) + 1 == len(offsets))
    # len(lengths) == batch_size * num_batches
    # pyre-ignore
    torch._check(len(lengths) % batch_size == 0)
    if weights is not None:
        # weights must have the same shape as values
        torch._check(values.shape == weights.shape)

    if selected_lengths_sum is None:
        length_indices = torch.cat(
            # pyre-ignore
            [indices + i * batch_size for i in range(num_batches)]
        )
        selected_lengths_sum = (
            # pyrefly: ignore [bad-assignment]
            torch.index_select(lengths, 0, length_indices)
            .sum()
            .item()
        )

    ret: list[torch.Tensor] = [
        # pyre-ignore
        values.new_empty([selected_lengths_sum]),
        lengths.new_empty([indices.shape[0] * num_batches]),
    ]

    if weights is not None:
        # pyre-fixme[6]: `selected_lengths_sum` may be float from .item()
        ret.append(weights.new_empty([selected_lengths_sum]))

    return ret


def batch_index_select_dim0_backward_cuda_impl_abstract(
    grad_output: torch.Tensor,
    dev_weights: torch.Tensor,
    weights_offsets: torch.Tensor,
    D_offsets: torch.Tensor,
    hash_size_cumsum: torch.Tensor,
    indices: torch.Tensor,
    max_segment_length_per_warp: int,
    grad_offsets: torch.Tensor,
    total_L_offsets: torch.Tensor,
    permute_output_dim_0_1: bool,
    saved_tensor: torch.Tensor,
) -> torch.Tensor:
    return grad_output.new_empty(dev_weights.shape)


def batch_index_select_dim0_forward_cpu_impl_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: list[int],
    input_rows: list[int],
    input_columns: list[int],
    permute_output_dim_0_1: bool,
) -> list[torch.Tensor]:
    # input lists must have the same length
    num_inputs = len(input_num_indices)
    torch._check(num_inputs == len(input_rows))
    torch._check(num_inputs == len(input_columns))

    if permute_output_dim_0_1 and guard_or_true(len(input_num_indices) > 0):
        # All num_indices must be the same if permute_output_dim_0_1 is True
        for x in input_num_indices:
            torch._check(x == input_num_indices[0])

    output_numel: int = sum([i * c for i, c in zip(input_num_indices, input_columns)])

    return [
        inputs.new_empty([output_numel]),
        inputs.new_empty([len(input_num_indices)], dtype=torch.int64),
        inputs.new_empty([len(input_rows)], dtype=torch.int64),
        inputs.new_empty([len(input_columns)], dtype=torch.int64),
        inputs.new_empty([num_inputs], dtype=torch.int64),  # indices_numels
        inputs.new_empty([1], dtype=torch.int64),  # saved_tensor
    ]


def batch_index_select_dim0_tensor_forward_cpu_impl_abstract(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    input_num_indices: torch.Tensor,
    input_rows: torch.Tensor,
    input_columns: torch.Tensor,
    permute_output_dim_0_1: bool,
) -> list[torch.Tensor]:
    # input lists must have the same length
    num_inputs = len(input_num_indices)
    torch._check(num_inputs == len(input_rows))
    torch._check(num_inputs == len(input_columns))

    output_numel = torch.library.get_ctx().new_dynamic_size()

    return [
        inputs.new_empty([output_numel]),
        inputs.new_empty([1], dtype=torch.int64),
    ]


def batch_index_select_dim0_backward_cpu_impl_abstract(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    indices_numels: torch.Tensor,
    input_num_indices: torch.Tensor,
    input_rows: torch.Tensor,
    input_columns: torch.Tensor,
    permute_output_dim_0_1: bool,
    saved_tensor: torch.Tensor,
) -> torch.Tensor:
    return grad_output.new_empty([torch.library.get_ctx().new_dynamic_size()])


def bounds_check_indices_abstract(
    rows_per_table: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    bounds_check_mode_int: int,
    bounds_check_warning: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
    B_offsets: torch.Tensor | None = None,
    max_B: SymInt | None = None,
    b_t_map: torch.Tensor | None = None,
    info_B_num_bits: int = -1,
    info_B_mask: int = -1,
    bounds_check_version: int = 1,
    prefetch_pipeline: bool = False,
) -> None:
    """
    This meta function is used to fake the bounds checking
    from the original function `fbgemm::bounds_check_indices`
    """
    return


def group_index_select_dim0_gpu_impl_abstract(
    inputs: list[torch.Tensor], group_size: int
) -> list[torch.Tensor]:
    """
    Calculate output shapes for group_index_select_dim0_gpu_impl
    without the actual data.
    """
    indices_group = inputs[:group_size]
    input_group = inputs[group_size:]
    torch._check(len(input_group) == group_size)

    ret = []
    for i in range(group_size):
        size = list(input_group[i].size())
        ret.append(input_group[i].new_empty([indices_group[i].size(0)] + size[1:]))

    if input_group[0].device.type == "cpu":
        ret.extend(torch.empty(0, dtype=torch.int64, device="cpu") for _ in range(2))
        return ret

    # args_tensor packs, in int64 units (must match the C++ forward layout in
    # sparse_ops_gpu.cpp, NUM_ARGS = 7): input_ptrs, output_ptrs, indices_ptrs,
    # sorted_indices_ptrs, reverse_indices_ptrs (5 * group_size) +
    # warp_offsets_group (group_size + 1) + num_cols_group (int32, packed 2 per
    # int64 -> ceil(group_size / 2)).
    args_tensor_numel = 6 * group_size + 1 + int(math.ceil(group_size / 2))

    ret.append(
        # sizeof(int64_t) = 8, torch.uint8 = at::kByte
        input_group[0].new_empty(
            args_tensor_numel * 8, dtype=torch.uint8, pin_memory=True
        )
    )

    # Saved args-offsets tensor: NUM_ARGS + 1 int64 entries (NUM_ARGS = 7).
    ret.append(torch.zeros(8, dtype=torch.int64, device="cpu"))

    return ret


def group_index_select_dim0_gpu_setup_abstract(
    inputs: list[torch.Tensor], group_size: int
) -> list[torch.Tensor]:
    """
    Calculate output shapes for group_index_select_dim0_gpu_setup (the forward
    impl's args_tensor and saved_data without the outputs) without the actual
    data. Must match the last two entries of
    group_index_select_dim0_gpu_impl_abstract.
    """
    return group_index_select_dim0_gpu_impl_abstract(inputs, group_size)[group_size:]


def group_index_select_dim0_gpu_backward_abstract(
    all_inputs: list[torch.Tensor], output_shape_group_ref: list[torch.SymInt]
) -> list[torch.Tensor]:
    """
    Calculate output shapes for group_index_select_dim0_gpu_backward
    without the actual data.
    """
    torch._check(len(all_inputs) > 3)
    group_size = (len(all_inputs) - 3) // 2
    ret = []

    # indices
    for _ in range(group_size):
        ret.append(all_inputs[0].new_empty(0))

    # inputs
    output_dim = len(output_shape_group_ref) // group_size
    for i in range(group_size):
        ret.append(
            all_inputs[0].new_empty(
                output_shape_group_ref[i * output_dim : (i + 1) * output_dim]
            )
        )

    return ret


def keyed_jagged_index_select_dim1_forward_cuda_impl_abstract(
    values: torch.Tensor,
    lengths: torch.Tensor,
    offsets: torch.Tensor,
    indices: torch.Tensor,
    batch_size: torch.SymInt,
    weights: torch.Tensor | None = None,
    selected_lengths_sum: torch.SymInt | None = None,
) -> list[torch.Tensor]:
    num_batches = lengths.size(0) // batch_size
    torch._check(lengths.size(0) + 1 == offsets.size(0))
    # pyre-fixme[58]: `%` is not supported for operand types `int` and `SymInt`.
    torch._check(lengths.size(0) % batch_size == 0)

    if weights is not None:
        # weights must have the same shape as values
        torch._check(values.shape == weights.shape)

    if selected_lengths_sum is None:
        selected_lengths_sum = torch.library.get_ctx().new_dynamic_size()

    torch._check(selected_lengths_sum >= 0)
    vlw: list[torch.Tensor] = [
        values.new_empty([selected_lengths_sum]),  # output
        lengths.new_empty([indices.shape[0] * num_batches]),  # output_lengths
    ]
    if weights is not None:
        vlw.append(weights.new_empty([selected_lengths_sum]))  # output_weights

    return [
        *vlw,
        offsets.new_empty([indices.shape[0] * num_batches]),  # output_offsets
        torch.empty([4], dtype=torch.int64, device="cpu"),  # saved_data_tensor
    ]


def keyed_jagged_index_select_dim1_backward_cuda_impl_abstract(
    grad: torch.Tensor,
    indices: torch.Tensor,
    grad_offsets: torch.Tensor,
    output_offsets: torch.Tensor,
    saved_tensor: torch.Tensor,
) -> torch.Tensor:
    return grad.new_empty([torch.library.get_ctx().new_dynamic_size()])


def permute_pooled_embs_split_abstract(
    pooled_embs: Tensor,
    offset_dim_list: Tensor,
    permute_list: Tensor,
    inv_offset_dim_list: Tensor,
    inv_permute_list: Tensor,
) -> Tensor:
    return torch.empty_like(pooled_embs)


def histogram_binning_calibration_abstract(
    logit: Tensor,
    bin_num_examples: Tensor,
    bin_num_positives: Tensor,
    positive_weight: float,
    lower_bound: float,
    upper_bound: float,
    bin_ctr_in_use_after: int,
    bin_ctr_weight_value: float,
) -> tuple[Tensor, Tensor]:
    # bin_ids must be allocated on logit's device to match the real kernel,
    # otherwise the faketensor opcheck fails with a device mismatch on GPU.
    return torch.empty_like(logit), torch.empty(
        [logit.numel()], dtype=torch.int64, device=logit.device
    )


def histogram_binning_calibration_by_feature_abstract(
    logit: Tensor,
    segment_value: Tensor,
    segment_lengths: Tensor,
    num_segments: int,
    bin_num_examples: Tensor,
    bin_num_positives: Tensor,
    num_bins: int,
    positive_weight: float,
    lower_bound: float,
    upper_bound: float,
    bin_ctr_in_use_after: int,
    bin_ctr_weight_value: float,
) -> tuple[Tensor, Tensor]:
    torch._check(bin_num_examples.numel() == bin_num_positives.numel())
    return torch.empty_like(logit), torch.empty(
        [logit.numel()], dtype=torch.int64, device=logit.device
    )


def float_to_hfp8_quantized(
    input: Tensor, ebits: int, exponent_bias: int, max_pos: float
) -> Tensor:
    return torch.empty_like(input, dtype=torch.uint8)


def hfp8_quantized_to_float(input: Tensor, ebits: int, exponent_bias: int) -> Tensor:
    return torch.empty_like(input, dtype=torch.float32)


def float_or_half_to_fused_nbit_rowwise_quantized_sbhalf(
    input_t: Tensor,
    bit_rate: int,
) -> Tensor:
    input_sizes = input_t.size()
    torch._check(len(input_sizes) == 2)
    nrows = input_sizes[0]
    ncols = input_sizes[1]
    num_elem_per_byte = 8 // bit_rate

    torch._check(ncols % (2 * num_elem_per_byte) == 0)
    output_columns = (ncols + num_elem_per_byte - 1) // num_elem_per_byte + 2 * 2
    output = torch.empty(
        (nrows, output_columns), device=input_t.device, dtype=torch.uint8
    )
    return output


def fused_nbit_rowwise_quantized_sb_half_to_float_or_half(
    input_t: Tensor,
    bit_rate: int,
    output_dtype: int = 0,
) -> Tensor:
    torch._check(output_dtype in [SparseType.FP32.as_int(), SparseType.FP16.as_int()])
    nrows = input_t.size(0)
    ncols = input_t.size(1)
    if input_t.dtype == torch.quint2x4:
        ncols = (ncols + 3) // 4
    elif input_t.dtype == torch.quint4x2:
        ncols = (ncols + 1) // 2
    num_elem_per_byte = 8 // bit_rate
    output_columns = (ncols - 2 * 2) * num_elem_per_byte
    if output_dtype == SparseType.FP32.as_int():
        return torch.empty(
            (nrows, output_columns), dtype=torch.float32, device=input_t.device
        )
    else:  # output_dtype is SparseType.FP16
        return torch.empty(
            (nrows, output_columns), dtype=torch.float16, device=input_t.device
        )


def fused_nbit_rowwise_quantized_sb_half_to_float(
    input_t: Tensor,
    bit_rate: int,
) -> Tensor:
    return fused_nbit_rowwise_quantized_sb_half_to_float_or_half(
        input_t, bit_rate, SparseType.FP32.as_int()
    )


def fused_nbit_rowwise_quantized_sb_half_to_half(
    input_t: Tensor,
    bit_rate: int,
) -> Tensor:
    return fused_nbit_rowwise_quantized_sb_half_to_float_or_half(
        input_t, bit_rate, SparseType.FP16.as_int()
    )


def fused_8_bit_rowwise_quantized_to_float_or_half(
    input_t: Tensor,
    output_dtype: int = 0,
    scale_bias_last: bool = True,
    quant_padding_float_type: bool = True,
) -> Tensor:
    torch._check(
        output_dtype
        in [
            SparseType.FP32.as_int(),
            SparseType.FP16.as_int(),
            SparseType.BF16.as_int(),
        ]
    )
    torch._check(quant_padding_float_type or not scale_bias_last)
    torch._check(input_t.dim() >= 2)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    quant_padding_size = 4 if quant_padding_float_type else 2
    ncols_aligned = (
        ncols
        if input_t.device.type == "cpu"
        else (ncols + quant_padding_size - 1) // quant_padding_size * quant_padding_size
    )
    output_columns = ncols_aligned - 2 * quant_padding_size
    output_shape[last_dim] = output_columns
    if output_dtype == SparseType.FP32.as_int():
        return torch.empty(output_shape, dtype=torch.float32, device=input_t.device)
    elif output_dtype == SparseType.FP16.as_int():
        return torch.empty(output_shape, dtype=torch.float16, device=input_t.device)
    else:  # output_dtype is SparseType.BF16
        return torch.empty(output_shape, dtype=torch.bfloat16, device=input_t.device)


def float_or_half_to_fused_8_bit_rowwise(
    input_t: Tensor,
) -> Tensor:
    torch._check(input_t.dim() >= 2)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    ncols_aligned = ncols if input_t.device.type == "cpu" else (ncols + 4 - 1) // 4 * 4
    output_columns = ncols_aligned + 2 * 4
    output_shape[last_dim] = output_columns
    return torch.empty(output_shape, dtype=torch.uint8, device=input_t.device)


def fused_8_bit_rowwise_quantized_to_float(
    input_t: Tensor,
    scale_bias_last: bool = True,
    quant_padding_float_type: bool = True,
) -> Tensor:
    torch._check(quant_padding_float_type or not scale_bias_last)
    torch._check(input_t.dim() >= 2)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    quant_padding_size = 4 if quant_padding_float_type else 2
    ncols_aligned = (
        ncols
        if input_t.device.type == "cpu"
        else (ncols + quant_padding_size - 1) // quant_padding_size * quant_padding_size
    )
    output_columns = ncols_aligned - 2 * quant_padding_size
    output_shape[last_dim] = output_columns
    return torch.empty(output_shape, dtype=torch.float32, device=input_t.device)


def fused_8_bit_rowwise_quantized_to_half(
    input_t: Tensor,
    scale_bias_last: bool = True,
    quant_padding_float_type: bool = True,
) -> Tensor:
    torch._check(quant_padding_float_type or not scale_bias_last)
    torch._check(input_t.dim() >= 2)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    quant_padding_size = 4 if quant_padding_float_type else 2
    ncols_aligned = (
        ncols
        if input_t.device.type == "cpu"
        else (ncols + quant_padding_size - 1) // quant_padding_size * quant_padding_size
    )
    output_columns = ncols_aligned - 2 * quant_padding_size
    output_shape[last_dim] = output_columns
    return torch.empty(output_shape, dtype=torch.float16, device=input_t.device)


def fused_8_bit_rowwise_quantized_to_bfloat16(
    input_t: Tensor,
) -> Tensor:
    torch._check(input_t.dim() >= 2)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    # Op schema takes only `input`; the kernel uses float (4-byte) scale/bias
    # padding, matching quant_padding_float_type=True in the sibling ops.
    quant_padding_size = 4
    ncols_aligned = (
        ncols
        if input_t.device.type == "cpu"
        else (ncols + quant_padding_size - 1) // quant_padding_size * quant_padding_size
    )
    output_columns = ncols_aligned - 2 * quant_padding_size
    output_shape[last_dim] = output_columns
    return torch.empty(output_shape, dtype=torch.bfloat16, device=input_t.device)


def float_to_padded_fp8_rowwise_quantized(
    input_t: Tensor,
    forward: bool,
    row_dim: int,
) -> Tensor:
    torch._check(row_dim > 0 and row_dim % 4 == 0)
    torch._check(input_t.dim() >= 1)
    last_dim = input_t.dim() - 1
    output_shape = list(input_t.shape)
    ncols = input_t.size(last_dim)
    # Per-bucket layout adds 8 bytes (float scale + int32 pad) per row_dim chunk.
    # See src/quantize_ops/quantize_padded_fp8_rowwise.cu.
    output_columns = (ncols + row_dim - 1) // row_dim * (row_dim + 8)
    output_shape[last_dim] = output_columns
    return torch.empty(output_shape, dtype=torch.uint8, device=input_t.device)


def padded_fp8_rowwise_quantized_to_float(
    input_t: Tensor,
    forward: bool,
    row_dim: int,
    output_last_dim: int = -1,
    output_dtype: int = 0,
) -> Tensor:
    torch._check(row_dim > 0 and row_dim % 4 == 0)
    torch._check(
        output_dtype
        in [
            SparseType.FP32.as_int(),
            SparseType.FP16.as_int(),
            SparseType.BF16.as_int(),
        ]
    )
    torch._check(input_t.dim() >= 1)
    last_dim = input_t.dim() - 1
    output_columns: int | torch.SymInt
    if output_last_dim >= 0:
        output_columns = output_last_dim
    else:
        # When output_last_dim is not supplied the kernel reads per-row pad
        # values, making the output column count data-dependent.
        output_columns = torch.library.get_ctx().new_dynamic_size()
        torch._check(output_columns >= 0)
    output_shape: list[int | torch.SymInt] = [*input_t.shape]
    output_shape[last_dim] = output_columns
    if output_dtype == SparseType.FP32.as_int():
        dtype = torch.float32
    elif output_dtype == SparseType.FP16.as_int():
        dtype = torch.float16
    else:
        dtype = torch.bfloat16
    return torch.empty(output_shape, dtype=dtype, device=input_t.device)


def generic_histogram_binning_calibration_by_feature(
    logit: Tensor,
    segment_value: Tensor,
    segment_lengths: Tensor,
    num_segments: int,
    bin_num_examples: Tensor,
    bin_num_positives: Tensor,
    bin_boundaries: Tensor,
    positive_weight: float,
    bin_ctr_in_use_after: int,
    bin_ctr_weight_value: float,
) -> tuple[Tensor, Tensor]:
    torch._check(bin_num_examples.numel() == bin_num_positives.numel())
    torch._check(
        bin_num_examples.numel() == (num_segments + 1) * (bin_boundaries.numel() + 1)
    )
    return torch.empty_like(logit), torch.empty(
        [logit.numel()], dtype=torch.int64, device=logit.device
    )


def permute_multi_embedding_function_impl_abstract(
    pooled_embs: list[Tensor],
    permutes: Tensor,
    in_shapes: Tensor,
    out_shapes: Tensor,
    out_lengths: list[int],
    reverse: bool = False,
) -> list[Tensor]:
    out_dtype = pooled_embs[0].dtype
    bs = pooled_embs[0].shape[0]
    torch._check(permutes.shape[1] == 6, lambda: "permutes must have 6 columns")

    output = []
    for i in range(len(out_lengths)):
        output.append(torch.empty([bs, out_lengths[i]], dtype=out_dtype))
    return output


def lengths_range_abstract(
    lengths: Tensor,
    output_shape: Sequence[int] | None = None,
) -> Tensor:
    torch._check(lengths.dim() == 1, lambda: "lengths must be a 1D tensor")
    output_size = 0
    if output_shape is not None:
        output_size = math.prod(output_shape)
    else:
        ctx = torch.library.get_ctx()
        output_size = ctx.new_dynamic_size()
    return lengths.new_empty([output_size], dtype=lengths.dtype)


def all_to_one_device(
    input_tensors: list[Tensor],
    target_device: torch.device,
) -> list[Tensor]:
    return [
        torch.empty_like(input_tensor, device=torch.device("meta"))
        for input_tensor in input_tensors
    ]


def sum_reduce_to_one(
    input_tensors: list[Tensor],
    target_device: torch.device,
) -> Tensor:
    torch._check(len(input_tensors) > 0, lambda: "reducing no tensor is undefined")
    # All tensors should have the same shape
    first_tensor = input_tensors[0]
    return torch.empty_like(first_tensor, device=torch.device("meta"))


def _setup() -> None:
    # pyre-ignore[16]
    _setup.done = getattr(_setup, "done", False)

    def impl_abstract(op_name: str, fn: Callable[..., Any]) -> None:
        # NOTE: Failures have occasionally been observed with register_fake,
        # where the error signatures can be found in:
        # https://github.com/pytorch/pytorch/blob/main/torch/_library/fake_impl.py
        #
        # To work around this, we first check if the kernel is already registered
        # for the following dispatch keys, and if so, we skip the registration.
        for dkey in ["CompositeImplicitAutograd", "Meta"]:
            if torch._C._dispatch_has_kernel_for_dispatch_key(op_name, dkey):
                return
        torch.library.register_fake(op_name, fn)

    def impl_autograd(
        op_name: str,
        fn: Callable[..., Any],
        setup_context: Callable[..., None] | None = None,
    ) -> None:
        name_split = op_name.split("::")
        key = f"{name_split[0]}/{name_split[-1]}/Autograd"
        if key not in torch.library._impls:
            torch.library.register_autograd(op_name, fn, setup_context=setup_context)

    # pyrefly: ignore [missing-attribute]
    if not _setup.done:
        impl_autograd(
            "fbgemm::permute_2D_sparse_data",
            permute_2D_sparse_data_backward,
            setup_context=permute_2D_sparse_data_setup_context,
        )

        impl_abstract("fbgemm::permute_2D_sparse_data", permute_2D_sparse_data_meta)
        # No autograd formula: the pre-allocated output buffers alias the
        # returned tensors, so this op is intentionally non-functional and
        # non-differentiable (the buffers are write-only outputs).
        impl_abstract(
            "fbgemm::permute_2D_sparse_preallocated_out",
            permute_2D_sparse_preallocated_out_meta,
        )
        # torch.package module copies share the runtime's operator registries.
        preallocated_op = torch.ops.fbgemm.permute_2D_sparse_preallocated_out.default
        if torch._C.DispatchKey.Functionalize not in preallocated_op.py_kernels:
            preallocated_op.py_functionalize_impl(
                permute_2D_sparse_preallocated_out_functionalize
            )
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "fbgemm::permute_2D_sparse_preallocated_out", "Functionalize"
        ):
            torch.library.impl(
                "fbgemm::permute_2D_sparse_preallocated_out", "Functionalize"
            )(permute_2D_sparse_preallocated_out_functionalize_cpp)
        impl_abstract(
            "fbgemm::jagged_1d_to_truncated_values",
            jagged_1d_to_truncated_values_meta,
        )
        impl_abstract(
            "fbgemm::jagged_unique_indices",
            jagged_unique_indices_meta,
        )
        impl_abstract(
            "fbgemm::jagged_acc_weights_and_counts",
            jagged_acc_weights_and_counts_meta,
        )
        impl_abstract(
            "fbgemm::jagged_hash_size_cumsum",
            jagged_hash_size_cumsum_meta,
        )
        impl_abstract("fbgemm::get_source_mask", get_source_mask_meta)
        impl_abstract("fbgemm::repeat_arange", repeat_arange_meta)
        impl_abstract(
            "fbgemm::permute_2D_sparse_data_input1D",
            permute_2D_sparse_data_input1D_meta,
        )
        impl_abstract("fbgemm::invert_permute", invert_permute_abstract)
        impl_abstract("fbgemm::permute_1D_sparse_data", permute_1D_sparse_data_meta)
        impl_abstract("fbgemm::masked_select_jagged_1d", masked_select_jagged_1d)
        impl_abstract("fbgemm::tbe_input_combine", tbe_input_combine_abstract)
        impl_abstract(
            "fbgemm::tbe_input_combine_with_length",
            tbe_input_combine_with_length_abstract,
        )
        impl_abstract(
            "fbgemm::jagged_index_select_2d_forward_v2",
            jagged_index_select_2d_forward_v2_abstract,
        )
        impl_abstract(
            "fbgemm::jagged_index_add_2d_forward_v2",
            jagged_index_add_2d_forward_v2_abstract,
        )
        impl_abstract(
            "fbgemm::expand_into_jagged_permute", expand_into_jagged_permute_meta
        )
        impl_abstract(
            "fbgemm::direct_mapped_lxu_cache_lookup",
            direct_mapped_lxu_cache_lookup_meta,
        )
        impl_abstract("fbgemm::pruned_hashmap_lookup", pruned_hashmap_lookup_meta)
        if hasattr(torch.ops.fbgemm, "initialize_nan_shared_mem"):
            impl_abstract(
                "fbgemm::initialize_nan_shared_mem",
                initialize_nan_shared_mem_meta,
            )
        impl_abstract("fbgemm::pruned_array_lookup", pruned_array_lookup_meta)
        impl_abstract(
            "fbgemm::int_nbit_split_embedding_codegen_lookup_function",
            int_nbit_split_embedding_codegen_lookup_function_meta,
        )
        impl_abstract(
            "fbgemm::int_nbit_split_embedding_codegen_lookup_function_epo_gpu_compatible_cpu",
            int_nbit_split_embedding_codegen_lookup_function_meta,
        )
        impl_abstract(
            "fbgemm::permute_sequence_embeddings",
            permute_sequence_embeddings_abstract,
        )
        impl_abstract(
            "fbgemm::bucketize_sparse_features",
            bucketize_sparse_features_abstract,
        )
        impl_abstract(
            "fbgemm::permute102_baddbmm_permute102",
            permute102_baddbmm_permute102_abstract,
        )
        impl_abstract(
            "fbgemm::bottom_k_per_row",
            bottom_k_per_row_abstract,
        )
        impl_abstract(
            "fbgemm::block_bucketize_sparse_features",
            block_bucketize_sparse_features_meta,
        )
        impl_abstract(
            "fbgemm::block_bucketize_sparse_features_inference",
            block_bucketize_sparse_features_inference_meta,
        )
        impl_abstract(
            "fbgemm::block_bucketize_sparse_features_2d_weights",
            block_bucketize_sparse_features_2d_weights_meta,
        )
        impl_abstract(
            "fbgemm::populate_bucketized_permute",
            populate_bucketized_permute_meta,
        )
        impl_abstract("fbgemm::merge_pooled_embeddings", merge_pooled_embeddings)
        impl_abstract(
            "fbgemm::permute_sparse_features", permute_sparse_features_abstract
        )
        impl_abstract("fbgemm::segment_sum_csr", segment_sum_csr_abstract)
        impl_abstract("fbgemm::dense_to_jagged_forward", dense_to_jagged_forward)
        impl_abstract("fbgemm::all_to_one_device", all_to_one_device)
        impl_abstract("fbgemm::sum_reduce_to_one", sum_reduce_to_one)
        impl_abstract(
            "fbgemm::batch_index_select_dim0", batch_index_select_dim0_abstract
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_tensor",
            batch_index_select_dim0_tensor_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_forward_cuda_impl",
            batch_index_select_dim0_forward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_tensor_forward_cuda_impl",
            batch_index_select_dim0_tensor_forward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_tensor_backward_cuda_impl",
            batch_index_select_dim0_tensor_backward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_backward_cuda_impl",
            batch_index_select_dim0_backward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::keyed_jagged_index_select_dim1",
            keyed_jagged_index_select_dim1_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_forward_cpu_impl",
            batch_index_select_dim0_forward_cpu_impl_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_tensor_forward_cpu_impl",
            batch_index_select_dim0_tensor_forward_cpu_impl_abstract,
        )
        impl_abstract(
            "fbgemm::batch_index_select_dim0_backward_cpu_impl",
            batch_index_select_dim0_backward_cpu_impl_abstract,
        )
        impl_abstract("fbgemm::bounds_check_indices", bounds_check_indices_abstract)
        impl_abstract(
            "fbgemm::group_index_select_dim0_gpu_impl",
            group_index_select_dim0_gpu_impl_abstract,
        )
        impl_abstract(
            "fbgemm::group_index_select_dim0_gpu_backward",
            group_index_select_dim0_gpu_backward_abstract,
        )
        impl_abstract(
            "fbgemm::group_index_select_dim0_gpu_setup",
            group_index_select_dim0_gpu_setup_abstract,
        )
        impl_abstract(
            "fbgemm::keyed_jagged_index_select_dim1_forward",
            keyed_jagged_index_select_dim1_forward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::keyed_jagged_index_select_dim1_backward",
            keyed_jagged_index_select_dim1_backward_cuda_impl_abstract,
        )
        impl_abstract(
            "fbgemm::permute_pooled_embs_split", permute_pooled_embs_split_abstract
        )
        impl_abstract(
            "fbgemm::histogram_binning_calibration",
            histogram_binning_calibration_abstract,
        )
        impl_abstract(
            "fbgemm::histogram_binning_calibration_by_feature",
            histogram_binning_calibration_by_feature_abstract,
        )
        impl_abstract(
            "fbgemm::generic_histogram_binning_calibration_by_feature",
            generic_histogram_binning_calibration_by_feature,
        )
        impl_abstract(
            "fbgemm::lengths_range",
            lengths_range_abstract,
        )
        impl_abstract(
            "fbgemm::permute_multi_embedding_function",
            permute_multi_embedding_function_impl_abstract,
        )
        impl_abstract(
            "fbgemm::FloatToHFP8Quantized",
            float_to_hfp8_quantized,
        )
        impl_abstract(
            "fbgemm::HFP8QuantizedToFloat",
            hfp8_quantized_to_float,
        )
        impl_abstract(
            "fbgemm::FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf",
            float_or_half_to_fused_nbit_rowwise_quantized_sbhalf,
        )
        impl_abstract(
            "fbgemm::FusedNBitRowwiseQuantizedSBHalfToFloatOrHalf",
            fused_nbit_rowwise_quantized_sb_half_to_float_or_half,
        )
        impl_abstract(
            "fbgemm::FloatToFusedNBitRowwiseQuantizedSBHalf",
            float_or_half_to_fused_nbit_rowwise_quantized_sbhalf,
        )
        impl_abstract(
            "fbgemm::HalfToFusedNBitRowwiseQuantizedSBHalf",
            float_or_half_to_fused_nbit_rowwise_quantized_sbhalf,
        )
        impl_abstract(
            "fbgemm::FusedNBitRowwiseQuantizedSBHalfToFloat",
            fused_nbit_rowwise_quantized_sb_half_to_float,
        )
        impl_abstract(
            "fbgemm::FusedNBitRowwiseQuantizedSBHalfToHalf",
            fused_nbit_rowwise_quantized_sb_half_to_half,
        )
        impl_abstract(
            "fbgemm::Fused8BitRowwiseQuantizedToFloatOrHalf",
            fused_8_bit_rowwise_quantized_to_float_or_half,
        )
        impl_abstract(
            "fbgemm::FloatToFused8BitRowwiseQuantized",
            float_or_half_to_fused_8_bit_rowwise,
        )
        impl_abstract(
            "fbgemm::FloatOrHalfToFused8BitRowwiseQuantized",
            float_or_half_to_fused_8_bit_rowwise,
        )
        impl_abstract(
            "fbgemm::HalfToFused8BitRowwiseQuantized",
            float_or_half_to_fused_8_bit_rowwise,
        )
        impl_abstract(
            "fbgemm::Fused8BitRowwiseQuantizedToFloat",
            fused_8_bit_rowwise_quantized_to_float,
        )
        impl_abstract(
            "fbgemm::Fused8BitRowwiseQuantizedToHalf",
            fused_8_bit_rowwise_quantized_to_half,
        )
        impl_abstract(
            "fbgemm::Fused8BitRowwiseQuantizedToBfloat16",
            fused_8_bit_rowwise_quantized_to_bfloat16,
        )
        impl_abstract(
            "fbgemm::FloatToPaddedFP8RowwiseQuantized",
            float_to_padded_fp8_rowwise_quantized,
        )
        impl_abstract(
            "fbgemm::PaddedFP8RowwiseQuantizedToFloat",
            padded_fp8_rowwise_quantized_to_float,
        )
        # pyrefly: ignore [missing-attribute]
        _setup.done = True


_setup()


@impl_abstract("fbgemm::reorder_batched_ad_lengths")
def reorder_batched_ad_lengths_abstract(
    cat_ad_lengths: Tensor,
    batch_offsets: Tensor,
    num_ads_in_batch: int,
    broadcast_lengths: bool = False,
    max_batch_size: int = 0,
) -> Tensor:
    if cat_ad_lengths.device.type == "cuda":
        torch._check(max_batch_size <= 0)
    if max_batch_size > 0:
        torch._check(not broadcast_lengths)
        torch._check(max_batch_size >= num_ads_in_batch)
        torch._check(
            num_ads_in_batch > 0,
            lambda: "max_batch_size requires positive num_ads_in_batch",
        )
        torch._check(cat_ad_lengths.numel() % num_ads_in_batch == 0)
        return cat_ad_lengths.new_zeros(
            (cat_ad_lengths.numel() // num_ads_in_batch * max_batch_size,)
        )
    if broadcast_lengths:
        torch._check(
            batch_offsets.numel() > 1,
            lambda: "broadcast_lengths requires at least one batch",
        )
        return cat_ad_lengths.new_empty(
            (cat_ad_lengths.numel() // (batch_offsets.numel() - 1) * num_ads_in_batch,)
        )
    return torch.empty_like(cat_ad_lengths)


@impl_abstract("fbgemm::reorder_batched_ad_indices")
def reorder_batched_ad_indices_abstract(
    cat_ad_offsets: Tensor,
    cat_ad_indices: Tensor,
    reordered_cat_ad_offsets: Tensor,
    batch_offsets: Tensor,
    num_ads_in_batch: int,
    broadcast_indices: bool = False,
    num_indices_after_broadcast: int = -1,
) -> Tensor:
    if broadcast_indices:
        torch._check(num_indices_after_broadcast >= 0)
        return cat_ad_indices.new_empty((num_indices_after_broadcast,))
    return torch.empty_like(cat_ad_indices)


@impl_abstract("fbgemm::cat_reorder_batched_ad_indices")
def cat_reorder_batched_ad_indices_abstract(
    cat_ad_offsets: Tensor,
    cat_ad_indices: list[Tensor],
    reordered_cat_ad_offsets: Tensor,
    batch_offsets: Tensor,
    num_ads_in_batch: int,
    broadcast_indices: bool,
    total_num_indices: int,
    pinned_memory: bool = False,
    max_batch_size: int = 0,
) -> Tensor:
    torch._check(total_num_indices >= 0)
    return cat_ad_indices[0].new_empty((total_num_indices,), pin_memory=pinned_memory)


@impl_abstract("fbgemm::reorder_batched_sequence_embeddings")
def reorder_batched_sequence_embeddings_abstract(
    cat_sequence_embeddings_offsets: Tensor,
    cat_sequence_embeddings: Tensor,
    reordered_cat_sequence_embeddings_offsets: Tensor,
    batch_offsets: Tensor,
    num_items_in_batch: int,
) -> Tensor:
    torch._check(cat_sequence_embeddings.dim() == 2)
    return torch.empty_like(cat_sequence_embeddings)

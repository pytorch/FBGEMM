/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "common.cuh"
#include "memory_utils_kernel.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

using namespace at;

namespace fbgemm_gpu {

// Freeing host/uvm memory with cudaFree[Host] requires a cuda context.
// If a uvm tensor is released from an arbitrary thread without a context
// then cuda helpfully create a new default context on the default device.
// If we have not used the default device before in this process cuda
// needs to also allocate a device context. However creating a device
// context requires device resources and may fail with out of memory error
// causing  cudaFree[Host] to fail with out of memory error.
// The solution is simply to remember the device from the allocation context
// and set the correct device in the thread before calling cudaFree[Host]

namespace {

struct CUDAHostMappedContext {
  void* ptr_;
  int cuda_device_;
  void (*dealloc_fn_)(void*);

  CUDAHostMappedContext(
      void* ptr,
      int cuda_device,
      void (*dealloc_fn)(void*) = nullptr)
      : ptr_(ptr),
        cuda_device_(cuda_device),
        dealloc_fn_(dealloc_fn ? dealloc_fn : &free) {}

  ~CUDAHostMappedContext() {
    at::cuda::OptionalCUDAGuard device_guard(cuda_device_);
    AT_CUDA_CHECK(cudaHostUnregister(ptr_));
    dealloc_fn_(ptr_);
  }

  static void release(void* ptr) {
    delete static_cast<CUDAHostMappedContext*>(ptr);
  }
};

struct CUDAManagedContext {
  void* ptr_;
  int cuda_device_;

  CUDAManagedContext(void* ptr, int cuda_device)
      : ptr_(ptr), cuda_device_(cuda_device) {};

  ~CUDAManagedContext() {
    at::cuda::OptionalCUDAGuard device_guard(cuda_device_);
    AT_CUDA_CHECK(cudaFree(ptr_));
  }

  static void release(void* ptr) {
    delete static_cast<CUDAManagedContext*>(ptr);
  }
};

// Keep a reference to the UVM memory allocation from the associated
// CPU Tensor to prevent lifetime issues (use after free)
struct CUDAManagedIndirectContext {
  Storage storage_;

  CUDAManagedIndirectContext(Storage storage) : storage_(std::move(storage)) {};

  static void release(void* ptr) {
    delete static_cast<CUDAManagedIndirectContext*>(ptr);
  }
};

// Same as CUDAManagedIndirectContext but for host-mapped (cudaHostRegister)
// tensors. Prevents the underlying CUDAHostMappedContext from being freed
// while a CPU-view or device-view tensor is still alive.
struct CUDAHostMappedIndirectContext {
  Storage storage_;

  CUDAHostMappedIndirectContext(Storage storage)
      : storage_(std::move(storage)) {};

  static void release(void* ptr) {
    delete static_cast<CUDAHostMappedIndirectContext*>(ptr);
  }
};

// Build a new tensor view over a host-mapped storage with the requested
// device tag, keeping `host_mapped_storage` (the Storage owning the
// CUDAHostMappedContext) alive via CUDAHostMappedIndirectContext. Used by both
// uvm_to_cpu (target_device=CPU, ptr=host pointer) and uvm_to_device_d
// (target_device=CUDA, ptr=device pointer from cudaHostGetDevicePointer).
// Passing the unwrapped direct-host-mapped Storage on chained calls keeps the
// indirect chain flat instead of nesting one indirect inside another.
Tensor make_host_mapped_view(
    const Tensor& t,
    Storage host_mapped_storage,
    void* ptr,
    const at::Device& target_device) {
  auto storage = Storage(
      Storage::use_byte_size_t(),
      t.storage().nbytes(),
      at::DataPtr(
          ptr,
          new CUDAHostMappedIndirectContext(std::move(host_mapped_storage)),
          &CUDAHostMappedIndirectContext::release,
          target_device),
      nullptr, /* allocator */
      /*resizable=*/false);
  return at::empty({0}, t.options().device(target_device))
      .set_(std::move(storage), t.storage_offset(), t.sizes(), t.strides());
}

// Resolve a tensor whose storage is either a direct CUDAHostMappedContext or
// a CUDAHostMappedIndirectContext (the result of a previous uvm_to_cpu /
// uvm_to_device_d call) back to the underlying host-mapped Storage and its
// CUDAHostMappedContext. Returns {Storage(), nullptr} if `t` is not a
// host-mapped tensor.
std::pair<Storage, CUDAHostMappedContext*> resolve_host_mapped(
    const Tensor& t) {
  const auto deleter = t.storage().data_ptr().get_deleter();
  if (deleter == &CUDAHostMappedContext::release) {
    auto* hcontext = t.storage().data_ptr().cast_context<CUDAHostMappedContext>(
        &CUDAHostMappedContext::release);
    TORCH_CHECK(hcontext != nullptr);
    return {t.storage(), hcontext};
  }
  if (deleter == &CUDAHostMappedIndirectContext::release) {
    auto* hictx =
        t.storage().data_ptr().cast_context<CUDAHostMappedIndirectContext>(
            &CUDAHostMappedIndirectContext::release);
    TORCH_CHECK(hictx != nullptr);
    auto* hcontext =
        hictx->storage_.data_ptr().cast_context<CUDAHostMappedContext>(
            &CUDAHostMappedContext::release);
    TORCH_CHECK(hcontext != nullptr);
    return {hictx->storage_, hcontext};
  }
  return {Storage(), nullptr};
}

// Get the default strides from the input Tensor dimensions
std::vector<int64_t> defaultStrides(IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t i = sizes.size(); i > 0; --i) {
    strides[i - 1] = stride;
    stride *= sizes[i - 1];
  }
  return strides;
}

// Allocate the ATen Tensor with unified managed memory (UVM)
Tensor new_managed_tensor_internal(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes) {
  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(self.get_device());

  auto strides = defaultStrides(sizes);
  size_t size_bytes =
      at::detail::computeStorageNbytes(sizes, strides, self.dtype().itemsize());
  void* ptr;
  AT_CUDA_CHECK(cudaMallocManaged(&ptr, size_bytes));

  // The memory allocated above can be accessed from CUDA and CPU
  // However Storage requires a specific device and we need to retain the cuda
  // device for releasing the memory (see "Freeing host/uvm memory with cudaFree
  // .." above. To access the memory from devices other then the one used for
  // allocation we need a new Storage object (with the new device) referring to
  // the original storage object. We force this indirection even for newly
  // allocated Tensors for code unification.

  auto real_storage = Storage(
      Storage::use_byte_size_t(),
      size_bytes,
      at::DataPtr(
          ptr,
          new CUDAManagedContext(ptr, self.get_device()),
          &CUDAManagedContext::release,
          {at::DeviceType::CUDA, self.device().index()}),
      nullptr, /* allocator */
      /*resizable=*/false);

  auto indirect_storage = Storage(
      Storage::use_byte_size_t(),
      size_bytes,
      at::DataPtr(
          ptr,
          new CUDAManagedIndirectContext(real_storage),
          &CUDAManagedIndirectContext::release,
          {at::DeviceType::CUDA, self.device().index()}),
      nullptr, /* allocator */
      /*resizable=*/false);

  return at::empty({0}, self.options())
      .set_(indirect_storage, 0, sizes, strides);
}

std::tuple<void*, size_t> adjust_to_page_boundaries(void* ptr, size_t size) {
  static uint64_t page_mask = ([]() -> uint64_t {
    uint64_t page_size = (uint64_t)sysconf(_SC_PAGESIZE);
    return (page_size - 1);
  })();

  uint64_t raw_ptr = (uint64_t)ptr;
  uint64_t raw_ptr_adjusted = raw_ptr & ~page_mask;
  uint64_t raw_ptr_end_adjusted = (raw_ptr + size + page_mask) & ~page_mask;
  uint64_t size_adjusted = raw_ptr_end_adjusted - raw_ptr_adjusted;

  // madvise requires the enclosing page address, which may precede ptr.
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return std::make_tuple((void*)raw_ptr_adjusted, (size_t)size_adjusted);
}

#ifdef USE_ROCM
using gpuMemLocation = hipMemLocation;
#else
using gpuMemLocation = cudaMemLocation;
#endif

#if ROCM_VERSION >= 70100
// In contrast to CUDA 13, which overrides the API signature of cudaMemAdvise,
// ROCm 7.0, adds hipMemAdvise_v2 to maintain backwards compatibiility.
//
// See:
// https://rocm.docs.amd.com/projects/HIP/en/develop/doxygen/html/group___memory_m.html
#define gpuMemAdvise hipMemAdvise_v2
#else
#define gpuMemAdvise cudaMemAdvise
#endif

#if CUDART_VERSION >= 13000 || ROCM_VERSION >= 70100

inline gpuMemLocation new_mem_location_from_device(const int device_id) {
  gpuMemLocation deviceLoc;
#ifdef USE_ROCM
  deviceLoc.type = hipMemLocationTypeDevice;
#else
  deviceLoc.type = cudaMemLocationTypeDevice;
#endif
  deviceLoc.id = device_id;
  return deviceLoc;
}

inline gpuMemLocation new_mem_location_cpu() {
  gpuMemLocation deviceLoc;
#ifdef USE_ROCM
  deviceLoc.type = hipMemLocationTypeHost;
#else
  deviceLoc.type = cudaMemLocationTypeHost;
#endif
  deviceLoc.id = cudaCpuDeviceId;
  return deviceLoc;
}

#endif

} // namespace

Tensor new_managed_tensor(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes) {
  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(self.get_device());

  Tensor t = new_managed_tensor_internal(self, sizes);

  void* ptr = t.data_ptr();
  size_t size_bytes = t.storage().nbytes();

  // Set preferred memory location to host memory
  AT_CUDA_CHECK(gpuMemAdvise(
      ptr,
      size_bytes,
      cudaMemAdviseSetPreferredLocation,
#if CUDART_VERSION >= 13000 || ROCM_VERSION >= 70100
      // Starting with CUDA 13, the deviceId arg (int) is replaced with
      // cudaMemLocation (struct)
      new_mem_location_cpu()
#else
      cudaCpuDeviceId
#endif
          ));

  // User hints with "accessed by": GPU will establish direct mapping of data
  // in CPU memory, no page faults will be generated
  AT_CUDA_CHECK(gpuMemAdvise(
      ptr,
      size_bytes,
      cudaMemAdviseSetAccessedBy,
#if CUDART_VERSION >= 13000 || ROCM_VERSION >= 70100
      new_mem_location_from_device(at::cuda::current_device())
#else
      at::cuda::current_device()
#endif
          ));

  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Work around fork issue - see uvm_mem_advice_dont_fork for details
  auto adjusted = adjust_to_page_boundaries(ptr, size_bytes);
  int result =
      madvise(std::get<0>(adjusted), std::get<1>(adjusted), MADV_DONTFORK);
  TORCH_CHECK(result == 0)

  return t;
}

// Allocate a cuda Tensor with unified managed memory (UVM) without the
// additional steps taked by new_managed_tensor above
Tensor new_vanilla_managed_tensor(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes) {
  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(self.get_device());

  return new_managed_tensor_internal(self, sizes);
}

Tensor new_host_mapped_tensor_with_allocator(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes,
    void* (*alloc_fn)(size_t),
    void (*dealloc_fn)(void*)) {
  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(self.get_device());
  TORCH_CHECK(
      (alloc_fn == nullptr) == (dealloc_fn == nullptr),
      "new_host_mapped_tensor_with_allocator requires alloc_fn and dealloc_fn to both be "
      "null or both be non-null");

  auto strides = defaultStrides(sizes);
  size_t size_bytes =
      at::detail::computeStorageNbytes(sizes, strides, self.dtype().itemsize());

  // When using cudaHostAlloc for large allocations, we found that it can
  // potentially take a global lock and lock out CUDA APIs from other processes.
  // The main cost in cudaHostAlloc is faulting/mapping the pages. So, instead
  // of using this cuda API, we can do regular malloc, pre-fault the pages, and
  // then do cudaHostRegister with GPU mapping flags to lock the pages, so we
  // can minimize the cost while holding this global lock.
  // CUDAHostMappedContext owns this allocation and its matching deallocator.
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  void* const ptr = alloc_fn ? alloc_fn(size_bytes) : malloc(size_bytes);

  // Pre-fault/map the pages by setting the first byte of the page
  // TODO: parallelize the mapping of pages with a threadpool executor
  const size_t pageSize = (size_t)sysconf(_SC_PAGESIZE);
  const size_t first_page_offset =
      (pageSize - (reinterpret_cast<uintptr_t>(ptr) & (pageSize - 1))) &
      (pageSize - 1);
  for (size_t offset = first_page_offset; offset < size_bytes;
       offset += pageSize) {
    static_cast<uint8_t*>(ptr)[offset] = 0;
  }

  AT_CUDA_CHECK(cudaHostRegister(
      ptr, size_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
  void* dev_ptr;
  AT_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, ptr, 0));

  auto storage = Storage(
      Storage::use_byte_size_t(),
      size_bytes,
      at::DataPtr(
          dev_ptr,
          new CUDAHostMappedContext(ptr, self.get_device(), dealloc_fn),
          &CUDAHostMappedContext::release,
          {at::DeviceType::CUDA, self.device().index()}),
      nullptr, /* allocator */
      /*resizable=*/false);
  return at::empty({0}, self.options())
      .set_(std::move(storage), 0, sizes, strides);
}

Tensor new_host_mapped_tensor(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes) {
  return new_host_mapped_tensor_with_allocator(self, sizes, nullptr, nullptr);
}

Tensor new_unified_tensor(
    const Tensor& self,
    const std::vector<std::int64_t>& sizes,
    bool is_host_mapped) {
  if (is_host_mapped) {
    VLOG(2) << "Allocate the ATen Tensor with cudaHostAlloc";
    return new_host_mapped_tensor(self, sizes);
  } else {
    VLOG(2) << "Allocate the ATen Tensor with cudaMallocManaged";
    return new_managed_tensor(self, sizes);
  }
}

bool uvm_storage_cuda(const Tensor& t) {
  auto deleter = t.storage().data_ptr().get_deleter();
  return deleter == &CUDAManagedIndirectContext::release ||
      deleter == &CUDAHostMappedContext::release ||
      deleter == &CUDAHostMappedIndirectContext::release;
}

// True for tensors backed by malloc + cudaHostRegister (i.e. allocated via
// new_host_mapped_tensor or new_unified_tensor(is_host_mapped=True)).
// cudaMemAdvise / cudaMemPrefetchAsync only support cudaMallocManaged memory;
// invoking them on host-mapped pointers returns cudaErrorInvalidValue.
bool is_host_mapped_uvm(const Tensor& t) {
  const auto deleter = t.storage().data_ptr().get_deleter();
  return deleter == &CUDAHostMappedContext::release ||
      deleter == &CUDAHostMappedIndirectContext::release;
}

bool is_uvm_tensor_cuda(const Tensor& t) {
  if (t.device().is_cpu()) {
    return false;
  }
  return uvm_storage_cuda(t);
}

Tensor uvm_to_cpu_cuda(const Tensor& t) {
  TORCH_CHECK(is_uvm_tensor_cuda(t));

  if (auto [host_mapped_storage, hcontext] = resolve_host_mapped(t);
      hcontext != nullptr) {
    return make_host_mapped_view(
        t,
        std::move(host_mapped_storage),
        hcontext->ptr_,
        {at::DeviceType::CPU});
  }

  // Managed memory path (original)
  auto* tcontext =
      t.storage().data_ptr().cast_context<CUDAManagedIndirectContext>(
          &CUDAManagedIndirectContext::release);
  TORCH_CHECK(tcontext != nullptr);
  auto* ocontext =
      tcontext->storage_.data_ptr().cast_context<CUDAManagedContext>(
          &CUDAManagedContext::release);
  auto storage = Storage(
      Storage::use_byte_size_t(),
      t.storage().nbytes(),
      at::DataPtr(
          ocontext->ptr_,
          new CUDAManagedIndirectContext(tcontext->storage_),
          &CUDAManagedIndirectContext::release,
          {at::DeviceType::CPU}),
      nullptr, /* allocator */
      /*resizable=*/false);
  return at::empty({0}, t.options().device(Device::Type::CPU))
      .set_(std::move(storage), t.storage_offset(), t.sizes(), t.strides());
}

Tensor uvm_to_device(const Tensor& self, const Tensor& prototype) {
  auto device = prototype.device();
  return uvm_to_device_d(self, device);
}

Tensor uvm_to_device_d(const Tensor& self, const at::Device& device) {
  TORCH_CHECK(is_uvm_tensor_cuda(self));

  if (auto [host_mapped_storage, hcontext] = resolve_host_mapped(self);
      hcontext != nullptr) {
    // Re-derive the device pointer from the host pointer rather than reusing
    // self.storage().data_ptr().get(): for a tensor produced by a previous
    // uvm_to_cpu call, that pointer is the *host* pointer, not the device one.
    void* dev_ptr;
    AT_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, hcontext->ptr_, 0));
    return make_host_mapped_view(
        self, std::move(host_mapped_storage), dev_ptr, device);
  }

  // Managed memory path (original)
  auto* tcontext =
      self.storage().data_ptr().cast_context<CUDAManagedIndirectContext>(
          &CUDAManagedIndirectContext::release);
  TORCH_CHECK(tcontext != nullptr);
  auto* ocontext =
      tcontext->storage_.data_ptr().cast_context<CUDAManagedContext>(
          &CUDAManagedContext::release);
  auto storage = Storage(
      Storage::use_byte_size_t(),
      self.storage().nbytes(),
      at::DataPtr(
          ocontext->ptr_,
          new CUDAManagedIndirectContext(tcontext->storage_),
          &CUDAManagedIndirectContext::release,
          device),
      nullptr, /* allocator */
      /*resizable=*/false);
  return at::empty({0}, self.options().device(device))
      .set_(
          std::move(storage),
          self.storage_offset(),
          self.sizes(),
          self.strides());
}

namespace {
int64_t uvm_get_guard_index(const Tensor& t) {
  TORCH_CHECK(uvm_storage_cuda(t));
  int cuda_device_index;
  if (t.is_cpu()) {
    // Host-mapped CPU views never reach this function: both
    // uvm_cuda_mem_advise and uvm_cuda_mem_prefetch_async early-return on
    // is_host_mapped_uvm(t) above. The only CPU-tensor path that reaches
    // uvm_get_guard_index is the managed-memory CPU view.
    auto* tcontext =
        t.storage().data_ptr().cast_context<CUDAManagedIndirectContext>(
            &CUDAManagedIndirectContext::release);
    TORCH_CHECK(tcontext != nullptr);
    auto* ocontext =
        tcontext->storage_.data_ptr().cast_context<CUDAManagedContext>(
            &CUDAManagedContext::release);
    TORCH_CHECK(ocontext != nullptr);
    cuda_device_index = static_cast<int64_t>(ocontext->cuda_device_);
  } else {
    TORCH_CHECK(t.is_cuda());
    // DeviceIndex is a signed numeric ID, not a character.
    // NOLINTNEXTLINE(bugprone-signed-char-misuse)
    cuda_device_index = t.get_device();
  }
  return cuda_device_index;
}
} // namespace

void uvm_cuda_mem_advise(const Tensor& self, int64_t cuda_memory_advise) {
  // cudaMemAdvise only applies to cudaMallocManaged memory. Host-mapped UVM
  // tensors (malloc + cudaHostRegister) are statically PCIe-mapped, with no
  // migration to advise on; the CUDA API returns cudaErrorInvalidValue. Treat
  // this as a no-op so callers don't need to special-case the allocator.
  if (is_host_mapped_uvm(self)) {
    return;
  }
  at::cuda::OptionalCUDAGuard device_guard;
  int64_t cuda_device_index = uvm_get_guard_index(self);
  int hint_device;
  if (self.is_cpu()) {
    hint_device = cudaCpuDeviceId;
  } else {
    TORCH_CHECK(self.is_cuda());
    hint_device = static_cast<int>(cuda_device_index);
  }

  void* ptr = self.data_ptr();
  size_t size_bytes = at::detail::computeStorageNbytes(
      self.sizes(), self.strides(), self.dtype().itemsize());

  device_guard.set_index(cuda_device_index);

  // FIXME: some advanced "cudaMemAdvise" flags are not supported by HIP.
  AT_CUDA_CHECK(gpuMemAdvise(
      ptr,
      size_bytes,
      static_cast<enum cudaMemoryAdvise>(cuda_memory_advise),
#if CUDART_VERSION >= 13000 || ROCM_VERSION >= 70100
      // Starting with CUDA 13, the deviceId arg (int) is replaced with a
      // cudaMemLocation (struct). CPU advice targets must use a host location;
      // wrapping cudaCpuDeviceId in a device-type location is invalid and the
      // API returns cudaErrorInvalidValue.
      self.is_cpu() ? new_mem_location_cpu()
                    : new_mem_location_from_device(hint_device)
#else
      hint_device
#endif
          ));
}

void uvm_cuda_mem_prefetch_async(
    const Tensor& self,
    std::optional<Tensor> device_t) {
  // cudaMemPrefetchAsync only applies to cudaMallocManaged memory; host-mapped
  // tensors have no migration to prefetch. See uvm_cuda_mem_advise note above.
  if (is_host_mapped_uvm(self)) {
    return;
  }
  // Call cudaMemPrefetchAsync on Tensor
  at::cuda::OptionalCUDAGuard device_guard;
  TORCH_CHECK(uvm_storage_cuda(self));
  TORCH_CHECK(self.is_cuda() || (self.is_cpu() && device_t.has_value()));
  TORCH_CHECK(!device_t.has_value() || device_t.value().is_cuda());

  int prefetch_device =
      (self.is_cpu()) ? cudaCpuDeviceId : static_cast<int>(self.get_device());

  const Tensor& context_t = device_t.has_value() ? device_t.value() : self;

  void* ptr = self.data_ptr();
  size_t size_bytes = at::detail::computeStorageNbytes(
      self.sizes(), self.strides(), self.dtype().itemsize());

  device_guard.set_index(context_t.get_device());

  auto stream = at::cuda::getCurrentCUDAStream();

  AT_CUDA_CHECK(cudaMemPrefetchAsync(
      ptr,
      size_bytes,
#if CUDART_VERSION >= 13000
      new_mem_location_from_device(prefetch_device),
      // Flags argument needs to be set to zero for now, see:
      // https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html
      0,
#else
      prefetch_device,
#endif
      stream));
}

void uvm_mem_advice_dont_fork(const Tensor& self) {
  // During fork() the uvm driver is called to copy VMA for UVM space.
  // The uvm driver then removes pmap entries for both child and parent.
  // Re-establishing the mappings for the paretn is slow.
  // This works around the issue by setting the UVM VMA to not be copied
  // into the child.
  TORCH_CHECK(uvm_storage_cuda(self));

  void* ptr = self.data_ptr();
  size_t size_bytes = at::detail::computeStorageNbytes(
      self.sizes(), self.strides(), self.dtype().itemsize());

  auto adjusted = adjust_to_page_boundaries(ptr, size_bytes);

  int result =
      madvise(std::get<0>(adjusted), std::get<1>(adjusted), MADV_DONTFORK);

  TORCH_CHECK_EQ(result, 0);
}

Tensor uvm_to_cpu_clone_cuda(const Tensor& t) {
  TORCH_CHECK(uvm_storage_cuda(t));
  TORCH_CHECK(t.is_contiguous());

  Tensor cpu_clone = at::empty_like(t, t.options().device(kCPU));

  size_t size_bytes = at::detail::computeStorageNbytes(
      t.sizes(), t.strides(), t.dtype().itemsize());

  std::copy_n(
      static_cast<const uint8_t*>(t.const_data_ptr()),
      size_bytes,
      static_cast<uint8_t*>(cpu_clone.data_ptr()));

  return cpu_clone;
}

void copy_to_shared(const Tensor& self) {
  // Make sure input is on the GPU
  TORCH_CHECK(self.device().is_cuda(), "Input tensor must be on CUDA device");

  // Fetch device properties
  const auto device = self.device().index();
  const auto properties = *at::cuda::getDeviceProperties(device);
  const auto nbytes = self.numel() * self.element_size();
  const auto shared_mem_per_block =
      static_cast<int64_t>(properties.sharedMemPerBlock);

  TORCH_CHECK(
      nbytes <= shared_mem_per_block,
      "Input tensor is too large to fit on shared memory");

  launch_copy_to_shared(
      reinterpret_cast<uint8_t*>(self.data_ptr()),
      nbytes,
      shared_mem_per_block,
      properties.multiProcessorCount,
      at::cuda::getCurrentCUDAStream());
}

void initialize_nan_shared_mem(int64_t device_index) {
  cudaDeviceProp prop;
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
  int total_shared_mem = prop.sharedMemPerBlock;
  // Allocate tensor of NaNs that we will copy to gpu.
  at::Device device = at::Device(at::kCUDA, device_index);
  Tensor nan_tensor = at::empty(
      total_shared_mem / sizeof(float),
      at::TensorOptions(at::kCUDA).dtype(at::kFloat).device(device));
  nan_tensor.fill_(std::numeric_limits<float>::quiet_NaN());
  // Invoke kernel to copy to shared memory.
  copy_to_shared(nan_tensor);
}

FBGEMM_GPU_ENUM_GLOGAL(uvm)

FBGEMM_GPU_ENUM_REGISTER_START(uvm, cudaMemory, Advise){
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseSetReadMostly,
        cudaMemAdviseSetReadMostly),
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseUnsetReadMostly,
        cudaMemAdviseUnsetReadMostly),
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseSetPreferredLocation,
        cudaMemAdviseSetPreferredLocation),
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseUnsetPreferredLocation,
        cudaMemAdviseUnsetPreferredLocation),
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseSetAccessedBy,
        cudaMemAdviseSetAccessedBy),
    FBGEMM_GPU_ENUM_ITEM(
        cudaMem,
        AdviseUnsetAccessedBy,
        cudaMemAdviseUnsetAccessedBy),
} FBGEMM_GPU_ENUM_REGISTER_END;

} // namespace fbgemm_gpu

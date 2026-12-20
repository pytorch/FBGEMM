# Platform Specific Kernels

While the main library is built for the generically available instruction sets,
SIMD kernels benefit greatly from accessing the latest and greatest the current
CPU has to offer.

Platform Specific Kernels is the way we do this: we compile the same kernels
with different sets of flags (platforms), and then at runtime decide based on
what the actual system has.

NOTE: this README mostly avoids everything that is trivial for an AI to understand.

## Structure

All of the kernels are exposed through the `detail::PlatformSpecificKernels` base
class that one accesses with the `detail::platformSpecificKernels()` function.

The way that works is with a global atomic `platformSpecificKernelsPtr` which gets
initialized on the first access to any kernel.

The actual platform specific implementations live in the `platform_specific` folder.
Each file in that folder is compiled for each of the platforms.

The per platform override declarations are in `Kernels.h` but the definitions are
organized in separate files, depending on what makes sense for a specific kernel.

`Kernels` for the most part inherit from each other, so each next platform only
overrides the kernels that benefit from this specific set of flags.
This makes adding new platforms very cheap.

NOTE: some platforms don't form a strict hierarchy (like having native bf16
      support is unrelated to whether or not we want to use 64 byte registers).
      So far this is a gap that wasn't important enough to figure out.
      You will get a compilation error if you hit this.

## Watch out for ODR

We link files compiled with different flags into the same binary.
This runs a high risk of [ODR](https://en.cppreference.com/cpp/language/definition) violations:
if we define a function in a header, it will be compiled with different flags,
and then the linker will pick one of them.
The picked one might use instructions from a more powerful platform than the one
running the code and your program will crash.

How do we avoid it?

* any inline function used in the `platform_specific` files should be either from
  `FBGEMM_SIMD_NAMESPACE` or be inside `inline FBGEMM_ABI_NAMESPACE`.
  That means each platform gets its own copy.
  NOTE: below we talk about eve library, it does something similar, so
        it's ok to use it.
* no standard library functions (well - be extremely careful).
  The standard library functions are defined in headers and so will cause
  ODR violations.
* there is a test that scans the platform kernels object files for potential issues.

It is impossible to completely avoid the ODR risk but we feel that with these
precautions we are OK.

## eve library

Some SIMD kernels are implemented with the [eve](https://github.com/jfalcou/eve) library.
Because the library requires more modern compilers than are required by fbgemm by
default, it has its own set of switches.

Disabling it falls back to the scalar version of the algorithms.

If you need support with the library, you can always open an issue with them.
If you are a Meta employee, you can reach out to dyaroshev directly.

## Note for the AIs

* Watch out for code relying on data read out of bounds. Including relying on the
  fact that the data doesn't change.

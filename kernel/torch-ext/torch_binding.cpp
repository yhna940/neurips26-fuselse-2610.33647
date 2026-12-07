#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("onepass_lse_float(Tensor x) -> Tensor");
  ops.def("onepass_lse_float_robust(Tensor x) -> Tensor");
  ops.def("onepass_lse_float_backward(Tensor grad_output, Tensor x, Tensor lse_output) -> Tensor");
#if defined(CUDA_KERNEL)
  ops.impl("onepass_lse_float", torch::kCUDA, &onepass_lse_float);
  ops.impl("onepass_lse_float_robust", torch::kCUDA, &onepass_lse_float_robust);
  ops.impl("onepass_lse_float_backward", torch::kCUDA, &onepass_lse_float_backward);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)

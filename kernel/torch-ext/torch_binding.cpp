#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("onepass_lse_float(Tensor x) -> Tensor");
  ops.def("onepass_lse_float_robust(Tensor x) -> Tensor");
  ops.def("onepass_lse_float_backward(Tensor grad_output, Tensor x, Tensor lse_output) -> Tensor");
  // Added in this repository (cross_entropy_ext.cu): float32 or bfloat16 input, float32 math.
  ops.def("lse_forward_ext(Tensor x, Tensor? target, int ignore_index, bool robust) -> (Tensor, Tensor)");
  ops.def("lse_backward_ext(Tensor grad_rows, Tensor x, Tensor lse, Tensor? target, int ignore_index) -> Tensor");
#if defined(CUDA_KERNEL)
  ops.impl("onepass_lse_float", torch::kCUDA, &onepass_lse_float);
  ops.impl("onepass_lse_float_robust", torch::kCUDA, &onepass_lse_float_robust);
  ops.impl("onepass_lse_float_backward", torch::kCUDA, &onepass_lse_float_backward);
  ops.impl("lse_forward_ext", torch::kCUDA, &lse_forward_ext);
  ops.impl("lse_backward_ext", torch::kCUDA, &lse_backward_ext);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)

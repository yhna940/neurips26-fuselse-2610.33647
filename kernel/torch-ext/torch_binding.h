#pragma once

#include <torch/torch.h>

// Defined in fuselse_cuda/fused_fp32_kernel.cu (upstream FuseLSE).
torch::Tensor onepass_lse_float(torch::Tensor x);
torch::Tensor onepass_lse_float_robust(torch::Tensor x);
torch::Tensor onepass_lse_float_backward(torch::Tensor grad_output, torch::Tensor x,
                                         torch::Tensor lse_output);

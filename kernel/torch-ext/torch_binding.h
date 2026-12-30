#pragma once

#include <torch/torch.h>

#include <optional>
#include <tuple>

// Defined in fuselse_cuda/fused_fp32_kernel.cu (upstream FuseLSE).
torch::Tensor onepass_lse_float(torch::Tensor x);
torch::Tensor onepass_lse_float_robust(torch::Tensor x);
torch::Tensor onepass_lse_float_backward(torch::Tensor grad_output, torch::Tensor x,
                                         torch::Tensor lse_output);

// Defined in fuselse_cuda/cross_entropy_ext.cu (added in this repository, not upstream).
std::tuple<torch::Tensor, torch::Tensor> lse_forward_ext(torch::Tensor x, std::optional<torch::Tensor> target,
                                                         int64_t ignore_index, bool robust);
torch::Tensor lse_backward_ext(torch::Tensor grad_rows, torch::Tensor x, torch::Tensor lse,
                               std::optional<torch::Tensor> target, int64_t ignore_index);

"""Row-wise float32 logsumexp on the FuseLSE paper's Table 6 shape.

(B, N) = (512, 128256): 512 rows of a Llama-3-sized vocabulary, inputs
U(-100, 0) as in the paper. The reference is eager torch.logsumexp.
"""

import torch

from kernels.benchmark import Benchmark


class FuselseBenchmark(Benchmark):
    def setup(self):
        gen = torch.Generator(device=self.device).manual_seed(0)
        self.x = torch.rand(512, 128256, device=self.device, generator=gen) * -100.0

    def benchmark_base(self):
        self.out = self.kernel.onepass_lse_float(self.x)

    def verify_base(self) -> torch.Tensor:
        return torch.logsumexp(self.x, dim=-1)

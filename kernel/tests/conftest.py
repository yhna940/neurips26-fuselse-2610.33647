import os

import pytest
import torch


@pytest.fixture(scope="session")
def device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("FuseLSE needs a CUDA GPU")
    return torch.device("cuda")


@pytest.fixture(scope="session")
def fuselse():
    """The kernel under test, loaded exactly as users load it.

    FUSELSE_KERNEL_DIR points at a local kernel folder (one holding build/); without it the
    build is downloaded from the Hub repository yhna/fuselse-kernel.
    """
    from pathlib import Path

    import kernels

    path = os.environ.get("FUSELSE_KERNEL_DIR")
    if path is None:
        from huggingface_hub import snapshot_download

        path = snapshot_download("yhna/fuselse-kernel")
    return kernels.get_local_kernel(Path(path))


def pytest_configure(config):
    config.addinivalue_line("markers", "kernels_ci: fast test run by the Kernel Hub CI")

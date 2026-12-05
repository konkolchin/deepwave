"""Load system ROCm 10 libs before torch/deepwave to avoid torch+rocm6.4 HSA skew."""
import ctypes

_LIBS = (
    "/opt/rocm/lib/libhsa-runtime64.so.1",
    "/opt/rocm/lib/libamdhip64.so.7",
    "/opt/rocm/lib/libhipfft.so",
    "/opt/rocm/lib/librocfft.so",
)
for _lib in _LIBS:
    try:
        ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

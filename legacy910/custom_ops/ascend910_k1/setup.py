from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent
TORCH_NPU_ROOT = Path(torch_npu.__file__).resolve().parent

setup(
    name="h3-ascend910-k1-tik",
    version="0.2.0",
    ext_modules=[
        CppExtension(
            name="_h3_ascend910_k1_tik",
            sources=[str(ROOT / "csrc" / "registration.cpp")],
            include_dirs=[str(TORCH_NPU_ROOT / "include")],
            library_dirs=[str(TORCH_NPU_ROOT / "lib")],
            libraries=["torch_npu"],
            extra_compile_args={"cxx": ["-O2", "-std=c++17"]},
            extra_link_args=[f"-Wl,-rpath,{TORCH_NPU_ROOT / 'lib'}"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

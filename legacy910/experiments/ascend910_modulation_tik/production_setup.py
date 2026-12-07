from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension


ROOT = Path(__file__).resolve().parent
TORCH_NPU_ROOT = Path(torch_npu.__file__).resolve().parent


setup(
    name="h3-ascend910-modulation-production-tik",
    version="0.1.0",
    ext_modules=[
        CppExtension(
            name="_h3_ascend910_modulation_production_tik",
            sources=[str(ROOT / "csrc" / "production_registration.cpp")],
            include_dirs=[str(TORCH_NPU_ROOT / "include")],
            library_dirs=[str(TORCH_NPU_ROOT / "lib")],
            libraries=["torch_npu"],
            extra_compile_args={"cxx": ["-O2", "-std=c++17"]},
            extra_link_args=[f"-Wl,-rpath,{TORCH_NPU_ROOT / 'lib'}"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

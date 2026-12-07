cmake_minimum_required(VERSION 3.18)
project(h3_ascend910_k1 LANGUAGES CXX)

find_package(Torch REQUIRED)
add_library(_h3_ascend910_k1_tik SHARED csrc/registration.cpp)
target_link_libraries(_h3_ascend910_k1_tik PRIVATE "${TORCH_LIBRARIES}")
target_compile_features(_h3_ascend910_k1_tik PRIVATE cxx_std_17)
set_target_properties(_h3_ascend910_k1_tik PROPERTIES PREFIX "")

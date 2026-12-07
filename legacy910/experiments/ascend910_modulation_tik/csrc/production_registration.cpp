#include <torch/extension.h>

#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

constexpr int64_t kTokens = 78336;
constexpr int64_t kHidden = 5376;
constexpr int64_t kParamRows = 9;
constexpr int64_t kIndexTokens = 78480;

void check_tensor(
    const at::Tensor& tensor,
    at::ScalarType dtype,
    at::IntArrayRef shape,
    const char* name) {
  TORCH_CHECK(tensor.device().type() == at::kPrivateUse1, name, " must be NPU");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has wrong dtype");
  TORCH_CHECK(tensor.sizes() == shape, name, " has wrong shape: ", tensor.sizes());
  TORCH_CHECK(
      tensor.is_contiguous() && tensor.storage_offset() == 0,
      name,
      " must be contiguous with storage_offset=0");
}

at::Tensor modulate_affine_production(
    const at::Tensor& x,
    const at::Tensor& scale,
    const at::Tensor& shift,
    const at::Tensor& indices) {
  check_tensor(x, at::kFloat, {kTokens, kHidden}, "x");
  check_tensor(scale, at::kHalf, {kParamRows, kHidden}, "scale");
  check_tensor(shift, at::kHalf, {kParamRows, kHidden}, "shift");
  check_tensor(indices, at::kInt, {kIndexTokens}, "indices");
  TORCH_CHECK(
      x.device() == scale.device() && x.device() == shift.device() &&
          x.device() == indices.device(),
      "affine inputs must share one NPU device");

  auto output = at_npu::native::empty_with_format(
      x.sizes(), x.options().dtype(at::kHalf), ACL_FORMAT_ND, false);
  at_npu::native::OpCommand command;
  command.Name("H3ModulateAffineProduction")
      .Input(x, "x", ACL_FORMAT_ND)
      .Input(scale, "scale", ACL_FORMAT_ND)
      .Input(shift, "shift", ACL_FORMAT_ND)
      .Input(indices, "indices", ACL_FORMAT_ND)
      .Output(output, "output", ACL_FORMAT_ND)
      .Run();
  return output;
}

at::Tensor gate_residual_production(
    const at::Tensor& residual,
    const at::Tensor& gate,
    const at::Tensor& other,
    const at::Tensor& indices) {
  check_tensor(residual, at::kFloat, {kTokens, kHidden}, "residual");
  check_tensor(gate, at::kHalf, {kParamRows, kHidden}, "gate");
  check_tensor(other, at::kHalf, {kTokens, kHidden}, "other");
  check_tensor(indices, at::kInt, {kIndexTokens}, "indices");
  TORCH_CHECK(
      residual.device() == gate.device() && residual.device() == other.device() &&
          residual.device() == indices.device(),
      "gated residual inputs must share one NPU device");

  auto output = at_npu::native::empty_with_format(
      residual.sizes(), residual.options(), ACL_FORMAT_ND, false);
  at_npu::native::OpCommand command;
  command.Name("H3GateResidualProduction")
      .Input(residual, "residual", ACL_FORMAT_ND)
      .Input(gate, "gate", ACL_FORMAT_ND)
      .Input(other, "other", ACL_FORMAT_ND)
      .Input(indices, "indices", ACL_FORMAT_ND)
      .Output(output, "output", ACL_FORMAT_ND)
      .Run();
  return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(h3_legacy910, m) {
  m.def(
      "modulate_affine_production(Tensor x, Tensor scale, Tensor shift, Tensor indices) -> Tensor");
  m.def(
      "gate_residual_production(Tensor residual, Tensor gate, Tensor other, Tensor indices) -> Tensor");
}

TORCH_LIBRARY_IMPL(h3_legacy910, PrivateUse1, m) {
  m.impl("modulate_affine_production", modulate_affine_production);
  m.impl("gate_residual_production", gate_residual_production);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}

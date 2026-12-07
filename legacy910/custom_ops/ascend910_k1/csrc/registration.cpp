#include <torch/extension.h>

#include <cmath>

#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

at::Tensor attention_k1(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double softmax_scale) {
  TORCH_CHECK(
      query.scalar_type() == at::kHalf && key.scalar_type() == at::kHalf &&
          value.scalar_type() == at::kHalf,
      "legacy Ascend910 K1 requires FP16 Q/K/V");
  TORCH_CHECK(
      query.dim() == 3 && query.size(1) == 7 && query.size(2) == 128,
      "legacy Ascend910 K1 requires query [T,7,128], got ",
      query.sizes());
  TORCH_CHECK(
      query.sizes() == key.sizes() && query.sizes() == value.sizes(),
      "legacy Ascend910 K1 requires equal Q/K/V shapes");
  TORCH_CHECK(
      query.device() == key.device() && query.device() == value.device(),
      "legacy Ascend910 K1 requires Q/K/V on one device");
  TORCH_CHECK(
      query.is_contiguous() && key.is_contiguous() && value.is_contiguous() &&
          query.storage_offset() == 0 && key.storage_offset() == 0 &&
          value.storage_offset() == 0,
      "legacy Ascend910 K1 requires contiguous zero-offset Q/K/V");
  TORCH_CHECK(
      std::isfinite(softmax_scale) && softmax_scale > 0.0,
      "legacy Ascend910 K1 requires a positive finite softmax scale");

  // The Apache-2.0 acctransformer kernel computes unscaled QK^T. Splitting
  // the requested scale evenly across Q and K preserves the attention ABI.
  const double qk_scale = std::sqrt(softmax_scale);
  auto q_nd = (query.transpose(0, 1).contiguous() * qk_scale).contiguous();
  auto k_nd = (key.transpose(0, 1).contiguous() * qk_scale).contiguous();
  auto v_nd = value.transpose(0, 1).contiguous();
  auto q_nz = at_npu::native::npu_format_cast(q_nd, 29);
  auto k_nz = at_npu::native::npu_format_cast(k_nd, 29);
  auto v_nz = at_npu::native::npu_format_cast(v_nd, 29);
  auto output_nz = at_npu::native::empty_with_format(
      q_nz.sizes(), q_nz.options(), 29, false);

  at_npu::native::OpCommand command;
  command.Name("FlashAttentionTik")
      .Input(q_nz, "q", ACL_FORMAT_FRACTAL_NZ)
      .Input(k_nz, "k", ACL_FORMAT_FRACTAL_NZ)
      .Input(v_nz, "v", ACL_FORMAT_FRACTAL_NZ)
      .Output(output_nz, "y", ACL_FORMAT_FRACTAL_NZ)
      .Run();

  auto output_nd = at_npu::native::npu_format_cast(output_nz, 0);
  return output_nd.transpose(0, 1).contiguous();
}

}  // namespace

TORCH_LIBRARY(h3_legacy910, m) {
  m.def(
      "attention_k1(Tensor query, Tensor key, Tensor value, float softmax_scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(h3_legacy910, PrivateUse1, m) {
  m.impl("attention_k1", attention_k1);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}

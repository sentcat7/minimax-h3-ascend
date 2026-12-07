#include "h3_modulation_production.h"

namespace ge {

IMPLEMT_COMMON_INFERFUNC(H3ModulateAffineProductionInferShape) {
  if (op.GetInputsSize() != 4 || op.GetOutputsSize() != 1) {
    return GRAPH_FAILED;
  }
  TensorDesc output = op.GetOutputDescByName("output");
  output.SetShape(op.GetInputDescByName("x").GetShape());
  output.SetDataType(DT_FLOAT16);
  output.SetFormat(op.GetInputDescByName("x").GetFormat());
  (void)op.UpdateOutputDesc("output", output);
  return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(H3ModulateAffineProduction, H3ModulateAffineProductionVerify) {
  return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(
    H3ModulateAffineProduction, H3ModulateAffineProductionInferShape);
VERIFY_FUNC_REG(
    H3ModulateAffineProduction, H3ModulateAffineProductionVerify);

IMPLEMT_COMMON_INFERFUNC(H3GateResidualProductionInferShape) {
  if (op.GetInputsSize() != 4 || op.GetOutputsSize() != 1) {
    return GRAPH_FAILED;
  }
  TensorDesc output = op.GetOutputDescByName("output");
  output.SetShape(op.GetInputDescByName("residual").GetShape());
  output.SetDataType(DT_FLOAT);
  output.SetFormat(op.GetInputDescByName("residual").GetFormat());
  (void)op.UpdateOutputDesc("output", output);
  return GRAPH_SUCCESS;
}

IMPLEMT_VERIFIER(H3GateResidualProduction, H3GateResidualProductionVerify) {
  return GRAPH_SUCCESS;
}

COMMON_INFER_FUNC_REG(
    H3GateResidualProduction, H3GateResidualProductionInferShape);
VERIFY_FUNC_REG(H3GateResidualProduction, H3GateResidualProductionVerify);

}  // namespace ge

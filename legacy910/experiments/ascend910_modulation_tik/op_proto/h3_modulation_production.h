#ifndef GE_OP_H3_MODULATION_PRODUCTION_H
#define GE_OP_H3_MODULATION_PRODUCTION_H

#include "graph/operator_reg.h"

namespace ge {

REG_OP(H3ModulateAffineProduction)
    .INPUT(x, TensorType({DT_FLOAT}))
    .INPUT(scale, TensorType({DT_FLOAT16}))
    .INPUT(shift, TensorType({DT_FLOAT16}))
    .INPUT(indices, TensorType({DT_INT32}))
    .OUTPUT(output, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(H3ModulateAffineProduction)

REG_OP(H3GateResidualProduction)
    .INPUT(residual, TensorType({DT_FLOAT}))
    .INPUT(gate, TensorType({DT_FLOAT16}))
    .INPUT(other, TensorType({DT_FLOAT16}))
    .INPUT(indices, TensorType({DT_INT32}))
    .OUTPUT(output, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(H3GateResidualProduction)

}  // namespace ge

#endif

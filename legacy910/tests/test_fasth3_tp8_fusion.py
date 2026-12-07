import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import pytest,torch
from fasth3_adapter import _ParamPatch,FastH3WeightFusion,FastH3AdapterError
from fuse_fasth3_tp8 import local_delta

@pytest.mark.parametrize("rule,layout,shape",[
 ("replicate","plain",(16,24)),("row_parallel_dim1","plain",(16,24)),
 ("column_parallel_dim0","plain",(16,24)),("column_parallel_dim0_fp32","plain",(16,24)),
 ("dit_grouped_qkv_local_reorder","q",(96,24)),("dit_fused_gate_up_local","swap_halves",(32,24))])
def test_local_fusion_matches_full_native_then_shard(rule,layout,shape):
 torch.manual_seed(18)
 if layout=="q":
  factors={slot:(torch.randn(4,shape[1]),torch.randn(shape[0]//3,4)) for slot in "qkv"}
 else:factors={layout:(torch.randn(4,shape[1]),torch.randn(shape[0],4))}
 patch=_ParamPatch(low_rank=factors,layout=layout,diff=torch.randn(*shape) if layout=="plain" else None)
 fusion=FastH3WeightFusion(source=Path("test"),patches={"x":patch},head_dim=4,requires_vsa=False)
 full=fusion.fuse("x",torch.zeros(shape))
 for rank in range(8):
  if rule=="dit_grouped_qkv_local_reorder":
   heads=full.reshape(8,3,4,shape[1]);expected=heads[rank:rank+1].transpose(0,1).reshape(12,shape[1])
  elif rule=="dit_fused_gate_up_local":
   gate,up=full.chunk(2,dim=0);expected=torch.cat((gate.chunk(8)[rank],up.chunk(8)[rank]))
  elif rule=="replicate":expected=full
  else:expected=full.chunk(8,dim=1 if rule=="row_parallel_dim1" else 0)[rank]
  plan={"rule":rule,"rank":rank,"shape":list(expected.shape),"source":{"shape":list(shape)},"key":"x"}
  torch.testing.assert_close(local_delta(patch,plan),expected,rtol=1e-5,atol=1e-5)

def test_incomplete_qkv_rejected():
 patch=_ParamPatch(low_rank={"q":(torch.ones(2,8),torch.ones(8,2))},layout="q")
 with pytest.raises(FastH3AdapterError,match="incomplete"):
  local_delta(patch,{"rule":"dit_grouped_qkv_local_reorder","rank":0,"shape":[3,8],"source":{"shape":[24,8]},"key":"x"})

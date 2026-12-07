import ast,os,types
from pathlib import Path
import pytest,torch
P=Path(__file__).resolve().parents[2]/"vendor/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
NAMES={"_legacy910_modulation_chunk_rows","_indexed_scale_shift_chunked","_indexed_gate_chunked","_modulate_scale_shift","_modulate_gate"}
@pytest.fixture
def scope():
    tree=ast.parse(P.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    assert len(nodes)==len(NAMES)
    platform=types.SimpleNamespace(is_cuda=lambda:False,is_rocm=lambda:False)
    env={"torch":torch,"os":os,"current_platform":platform,"_legacy910_modulation_custom_op_enabled":lambda:False,"_modulation_profile_enabled":lambda:False}
    module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*nodes],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(P),"exec"),env);return env
@pytest.mark.parametrize("chunk",[1,8,16,65,128])
@pytest.mark.parametrize("dtype",[torch.float16,torch.float32])
def test_affine_preserves_promotion_and_input(scope,chunk,dtype):
    g=torch.Generator().manual_seed(812);x=torch.randn(65,37,generator=g,dtype=torch.float32);scale=torch.randn(9,37,generator=g,dtype=torch.float16);shift=torch.randn(9,37,generator=g,dtype=torch.float16)
    idx=torch.randint(9,(195,),generator=g)[::3];before=x.clone()
    expected=(x*(1.0+scale.index_select(0,idx))+shift.index_select(0,idx)).to(dtype)
    actual=scope['_indexed_scale_shift_chunked'](x,shift,scale,idx,dtype=dtype,chunk_rows=chunk)
    assert torch.equal(actual,expected);assert actual.dtype==dtype;assert torch.equal(x,before)
@pytest.mark.parametrize("chunk",[1,8,16,65,128])
@pytest.mark.parametrize("other_dtype",[torch.float16,torch.float32])
def test_gate_preserves_product_rounding_and_input(scope,chunk,other_dtype):
    g=torch.Generator().manual_seed(91);x=torch.randn(65,37,generator=g,dtype=torch.float32);other=torch.randn(65,37,generator=g,dtype=other_dtype);gate=torch.randn(9,37,generator=g,dtype=torch.float16);idx=torch.randint(9,(65,),generator=g);before=x.clone()
    expected=(x+gate.index_select(0,idx)*other).to(torch.float32)
    actual=scope['_indexed_gate_chunked'](x,gate,other,idx,dtype=torch.float32,chunk_rows=chunk)
    assert torch.equal(actual,expected);assert torch.equal(x,before)
def test_dispatch_and_default(scope,monkeypatch):
    x=torch.ones(17,13,dtype=torch.float32);a=torch.ones(9,13,dtype=torch.float16);idx=torch.arange(17)%9
    monkeypatch.setenv('H3_910_MODULATION_CHUNK_ROWS','8')
    assert scope['_legacy910_modulation_chunk_rows'](x,idx)==0
    original=scope['_modulate_scale_shift'](x,a,a,idx,dtype=torch.float16)
    scope['_legacy910_modulation_chunk_rows']=lambda x,i:8
    assert torch.equal(scope['_modulate_scale_shift'](x,a,a,idx,dtype=torch.float16),original)
    assert torch.equal(scope['_modulate_gate'](x,a,x.half(),idx,dtype=torch.float32),x+a.index_select(0,idx)*x.half())
def test_optin_shape_guard(scope,monkeypatch):
    x=types.SimpleNamespace(device=types.SimpleNamespace(type='npu'),ndim=2,is_contiguous=lambda:True,shape=(65,13));idx=torch.zeros(65,dtype=torch.long)
    monkeypatch.delenv('H3_910_MODULATION_CHUNK_ROWS',raising=False);assert scope['_legacy910_modulation_chunk_rows'](x,idx)==0
    monkeypatch.setenv('H3_910_MODULATION_CHUNK_ROWS','8');assert scope['_legacy910_modulation_chunk_rows'](x,idx)==8
    assert scope['_legacy910_modulation_chunk_rows'](x,idx[:-1])==0
@pytest.mark.parametrize('name',['_indexed_scale_shift_chunked','_indexed_gate_chunked'])
def test_invalid_chunk_rejected(scope,name):
    x=torch.zeros(1,2);a=torch.zeros(9,2);idx=torch.zeros(1,dtype=torch.long)
    args=(x,a,a,idx) if 'scale_shift' in name else (x,a,x,idx)
    with pytest.raises(ValueError):scope[name](*args,dtype=torch.float32,chunk_rows=0)

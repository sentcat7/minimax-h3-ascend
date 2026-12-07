import ast,os
from pathlib import Path
import pytest
P=Path(__file__).resolve().parents[2]/"vendor/sglang/python/sglang/multimodal_gen/runtime/loader/component_loaders/text_encoder_loader.py"
def policy():
 t=ast.parse(P.read_text());n=next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='_legacy910_h3_folded_component_offload');scope={'os':os};exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(P),'exec'),scope);return scope[n.name]
@pytest.mark.parametrize('name,tp,cpu,mode,device,enabled,expected',[
 ('MiniMaxH3Qwen3VLEncoder',8,True,'component-offload','npu','1',True),
 ('MiniMaxH3Qwen3VLEncoder',8,True,'component-offload','npu','0',False),
 ('MiniMaxH3Qwen3VLEncoder',8,False,'component-offload','npu','1',False),
 ('MiniMaxH3Qwen3VLEncoder',1,True,'component-offload','npu','1',False),
 ('MiniMaxH3Qwen3VLEncoder',8,True,'layerwise-offload','npu','1',False),
 ('MiniMaxH3Qwen3VLEncoder',8,True,'component-offload','cuda','1',False),
 ('OtherEncoder',8,True,'component-offload','npu','1',False),
])
def test_scope(monkeypatch,name,tp,cpu,mode,device,enabled,expected):
 monkeypatch.setenv('H3_910_FOLDED_ENCODER_COMPONENT_OFFLOAD',enabled)
 assert policy()(name,tp,starts_on_cpu=cpu,residency_mode=mode,device_type=device) is expected

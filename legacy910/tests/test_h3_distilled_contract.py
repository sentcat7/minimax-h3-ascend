import ast,json,math,os,sys,types
from pathlib import Path
from collections.abc import Mapping
from types import SimpleNamespace as NS
import pytest,torch
ROOT=Path(__file__).resolve().parents[2]
STAGE=ROOT/"vendor/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3"
sys.path.insert(0,str(ROOT/"legacy910/tools"))
from fuse_fasth3_tp8 import CONTRACT

def load_stage(monkeypatch,tmp_path,contract=CONTRACT):
 mod=types.ModuleType("time_request_test")
 exec(compile((STAGE/"time_request.py").read_text(),"time_request.py","exec"),mod.__dict__)
 monkeypatch.setitem(sys.modules,"sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request",mod)
 tree=ast.parse((STAGE/"stages/timestep_preparation.py").read_text())
 node=next(x for x in tree.body if isinstance(x,ast.ClassDef))
 scope=dict(torch=torch,math=math,json=json,os=os,Path=Path,Mapping=Mapping,PipelineStage=object,MINIMAX_H3_SIGMAS_EXTRA_KEY="sigmas")
 code=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])
 exec(compile(ast.fix_missing_locations(code),"stage.py","exec"),scope)
 (tmp_path/"manifest.json").write_text(json.dumps({} if contract is None else {"distillation":contract}))
 monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT",str(tmp_path))
 return scope[node.name]()

def batch_plan(task="t2va",steps=4,video=12,audio=3):
 return NS(num_inference_steps=steps,extra={},sampling_params=NS(guidance_scale=1.0)),NS(task=task,flow_shift=video,audio_flow_shift=audio,default_flow_shift=12,default_audio_flow_shift=3)

def test_fast_schedule(monkeypatch,tmp_path):
 stage=load_stage(monkeypatch,tmp_path);batch,plan=batch_plan();stage._generate_sigmas_from_plan(batch,plan)
 for key,shift in [("video",12),("audio",3)]:
  q=torch.tensor([.999,.749,.5,.25,0],dtype=torch.float32)
  assert batch.extra["sigmas"][key]==(shift*q/(1+(shift-1)*q)).tolist()
 stage._publish_native_timestep_state(batch)
 assert len(batch.timesteps)==4 and len(batch.sigmas)==5

@pytest.mark.parametrize("task,steps,video,audio",[("fl2va",4,12,3),("t2va",10,12,3),("t2va",4,6,3),("t2va",4,12,6)])
def test_incompatible_requests_rejected(monkeypatch,tmp_path,task,steps,video,audio):
 stage=load_stage(monkeypatch,tmp_path);batch,plan=batch_plan(task,steps,video,audio)
 with pytest.raises(ValueError,match="fasth3"):stage._generate_sigmas_from_plan(batch,plan)

def test_base_model_schedule_unchanged(monkeypatch,tmp_path):
 stage=load_stage(monkeypatch,tmp_path,None);batch,plan=batch_plan("fl2va",10);stage._generate_sigmas_from_plan(batch,plan)
 q=torch.linspace(1,0,11)
 assert batch.extra["sigmas"]["video"]==(12*q/(1+11*q)).tolist()

def test_cache_wrapper_routes_per_block_adaln():
 tree=ast.parse((ROOT/"vendor/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py").read_text())
 fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="_select_block_adaln_params")
 scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),"adaln.py","exec"),scope)
 choose=scope[fn.name]
 from cache_dit.caching.cache_blocks.pattern_3_4_5 import CachedBlocks_Pattern_3_4_5
 class Probe(torch.nn.Module):
  def __init__(self,index):super().__init__();self.index=index
  def forward(self,x,**kwargs):return x+choose("blocks."+str(self.index),None,kwargs["adaln_params_by_block"])[0]
 wrapper=CachedBlocks_Pattern_3_4_5.__new__(CachedBlocks_Pattern_3_4_5);torch.nn.Module.__init__(wrapper)
 wrapper.transformer_blocks=torch.nn.ModuleList([Probe(0),Probe(1)])
 out,_=wrapper.call_blocks(torch.zeros(1),adaln_params_by_block=((torch.tensor([2.]),),(torch.tensor([7.]),)))
 assert out.item()==9


def test_lightx_contract_and_training_update(monkeypatch,tmp_path):
 from lightx_h3_adapter import CONTRACT as LIGHTX
 stage=load_stage(monkeypatch,tmp_path,LIGHTX)
 batch,plan=batch_plan("fl2va",4,6,3);stage._generate_sigmas_from_plan(batch,plan)
 assert batch.extra["minimax_h3_step_update"]=="training_euler"
 tree=ast.parse((STAGE/"denoise_loop.py").read_text())
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_minimax_h3_update_target_rows_")
 scope={"torch":torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),"update.py","exec"),scope)
 update=scope[fn.name];torch.manual_seed(31)
 for current,following in zip(batch.extra["sigmas"]["video"],batch.extra["sigmas"]["video"][1:]):
  x=torch.randn(3,7);v=torch.randn(3,7);expected=x+(current-following)*v
  update(x,v,sigma_t=torch.tensor(current),sigma_curr=current,sigma_ratio=torch.tensor(following/current),one_minus_sigma_ratio=torch.tensor(1-following/current),denoised_scratch=torch.empty_like(x),training_delta=current-following)
  torch.testing.assert_close(x,expected,rtol=0,atol=0)


def test_lightx_defaults_come_from_distilled_contract(monkeypatch,tmp_path):
 from lightx_h3_adapter import CONTRACT as LIGHTX
 stage=load_stage(monkeypatch,tmp_path,LIGHTX)
 batch,plan=batch_plan("fl2va",4,None,None)
 stage._generate_sigmas_from_plan(batch,plan)
 q=torch.tensor([1.,.75,.5,.25,0.])
 assert batch.extra["sigmas"]["video"]==(6*q/(1+5*q)).tolist()

def test_distilled_admission_rejects_before_encoding(monkeypatch,tmp_path):
 schedule=load_stage(monkeypatch,tmp_path)
 batch,plan=batch_plan("fl2va",4);batch.sampling_params.task="fl2va"
 tree=ast.parse((STAGE/"release_metadata.py").read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="MiniMaxH3PartitionAdmissionStage")
 scope={"PipelineStage":object,"minimax_h3_plan_from_batch":lambda b:plan}
 module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])
 exec(compile(ast.fix_missing_locations(module),"admission.py","exec"),scope)
 obj=scope[node.name].__new__(scope[node.name]);obj.metadata=NS(canonical_task=lambda t:t);obj._distillation_stage=schedule
 with pytest.raises(ValueError,match="fasth3"):obj.forward(batch,NS())

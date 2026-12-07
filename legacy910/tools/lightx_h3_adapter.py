# SPDX-License-Identifier: Apache-2.0
"""Strict loader for the hash-pinned LightX2V 4-step v1.0 768p adapter.

Scale alpha/rank*strength follows ModelTC/LightX2V minimax_h3/lora.py.
The diffusers-to-native QKV/MLP layouts are shared with the FastH3 parser.
"""
from pathlib import Path
from safetensors import safe_open
from fasth3_adapter import FastH3WeightFusion,FastH3AdapterError,_ParamPatch,_resolve_native_target,_check_block_coverage
SHA256="1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c"
CONTRACT={"kind":"lightx-h3-turbo-v1-768p","tasks":["t2va","fl2va"],"steps":4,
 "base_schedule":[1.0,.75,.5,.25,0.0],"video_shift":6.0,"audio_shift":3.0,
 "guidance_scale":1.0,"step_update":"training_euler","adapter_sha256":SHA256}

def load(path):
 patches={};seen={};count=0
 with safe_open(path,framework="pt",device="cpu") as f:
  metadata=f.metadata() or {}
  if metadata.get("key_format")!="minimax-h3-diffusers" or metadata.get("alpha")!="128":
   raise FastH3AdapterError("Unexpected LightX2V adapter metadata")
  for key in f.keys():
   role=None
   for suffix,candidate in [(".lora_A.default.weight","a"),(".lora_B.default.weight","b")]:
    if key.endswith(suffix):module=key[:-len(suffix)];role=candidate;break
   if role is None:raise FastH3AdapterError("Unsupported LightX2V tensor: "+key)
   target=_resolve_native_target(module)
   if target is None:raise FastH3AdapterError("Unknown LightX2V target: "+module)
   native,layout,block=target
   if block is not None:seen.setdefault(block[0],set()).add(block[1])
   patch=patches.setdefault(native+".weight",_ParamPatch(layout=layout))
   a,b=patch.low_rank.get(layout,(None,None));value=f.get_tensor(key)
   if value.ndim!=2:raise FastH3AdapterError("Invalid LoRA matrix")
   if (a if role=="a" else b) is not None:raise FastH3AdapterError("Duplicate LoRA factor")
   patch.low_rank[layout]=(value,b) if role=="a" else (a,value);count+=1
 if count!=624:raise FastH3AdapterError("Incomplete LightX2V v1 payload")
 _check_block_coverage(seen,expected={"blocks.":50,"token_refiner.blocks.":2},weights_path=Path(path))
 for patch in patches.values():
  for slot,(a,b) in list(patch.low_rank.items()):
   if a is None or b is None or a.shape[0]!=128 or b.shape[1]!=a.shape[0]:
    raise FastH3AdapterError("Invalid rank-128 LoRA pair")
   # alpha=128/rank=128, strength=1 -> scale=1; do not rescale factors.
 return FastH3WeightFusion(source=Path(path),patches=patches,head_dim=128,requires_vsa=False)

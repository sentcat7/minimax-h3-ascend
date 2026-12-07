# SPDX-License-Identifier: Apache-2.0
"""Offline FastH3 Dense fusion into an immutable legacy910 TP8 checkpoint.

The base is already FP16/F32. Fusion widens it and adapter deltas to F32,
then returns to the base dtype; this does not claim BF16 release parity.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, struct, time
from pathlib import Path
import torch
from safetensors import safe_open
from fasth3_adapter import FastH3WeightFusion, FastH3AdapterError, _swap_halves

ADAPTER_SHA256 = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"
CONTRACT = {"kind":"fasth3-dense-preview-v1", "tasks":["t2va"], "steps":4,
            "base_schedule":[0.999,0.749,0.5,0.25,0.0], "video_shift":12.0,
            "audio_shift":3.0, "guidance_scale":1.0, "adapter_sha256":ADAPTER_SHA256}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
    return h.hexdigest()

def local_plain(value, plan):
    rule=plan["rule"]; rank=plan["rank"]
    if rule=="replicate":return value
    dim=1 if rule=="row_parallel_dim1" else 0
    if rule not in {"row_parallel_dim1","column_parallel_dim0","column_parallel_dim0_fp32"}:
        raise FastH3AdapterError("full-rank diff has unsupported layout: "+rule)
    if value.shape[dim]%8:raise FastH3AdapterError("indivisible TP8 delta")
    return value.chunk(8,dim=dim)[rank]

def local_delta(patch, plan):
    rule=plan["rule"]; rank=plan["rank"]; shape=tuple(plan["source"]["shape"])
    delta=None
    if patch.low_rank:
        if patch.layout in {"q","k","v"}:
            if rule!="dit_grouped_qkv_local_reorder" or set(patch.low_rank)!={"q","k","v"}:
                raise FastH3AdapterError("incomplete or misplaced grouped QKV delta")
            parts=[]
            for slot in ("q","k","v"):
                a,b=patch.low_rank[slot]
                if (b.shape[0]*3,a.shape[1])!=shape or b.shape[1]!=a.shape[0]:
                    raise FastH3AdapterError("QKV factor shape mismatch")
                parts.append(b.chunk(8,dim=0)[rank].float() @ a.float())
            delta=torch.cat(parts,dim=0)
        else:
            a,b=patch.low_rank[patch.layout]
            if (b.shape[0],a.shape[1])!=shape or b.shape[1]!=a.shape[0]:
                raise FastH3AdapterError("factor shape mismatch")
            if patch.layout=="swap_halves":
                if rule!="dit_fused_gate_up_local":raise FastH3AdapterError("misplaced fused MLP")
                b=_swap_halves(b)
                gate,up=b.chunk(2,dim=0)
                b=torch.cat((gate.chunk(8,dim=0)[rank],up.chunk(8,dim=0)[rank]),dim=0)
            elif rule=="row_parallel_dim1":a=a.chunk(8,dim=1)[rank]
            elif rule in {"column_parallel_dim0","column_parallel_dim0_fp32"}:b=b.chunk(8,dim=0)[rank]
            elif rule!="replicate":raise FastH3AdapterError("unknown factor sharding: "+rule)
            delta=b.float() @ a.float()
    if patch.diff is not None:
        if tuple(patch.diff.shape)!=shape:raise FastH3AdapterError("diff shape mismatch")
        diff=local_plain(patch.diff,plan).float()
        delta=diff if delta is None else delta+diff
    if delta is None or tuple(delta.shape)!=tuple(plan["shape"]):
        raise FastH3AdapterError("local delta shape mismatch for "+plan["key"])
    return delta

def write_fused(source, target, plans, fusion):
    ordered=sorted(plans,key=lambda p:p["key"]);header={};offset=0
    for p in ordered:
        size=math.prod(p["shape"])*{"F16":2,"F32":4}[p["dtype"]]
        header[p["key"]]={"dtype":p["dtype"],"shape":p["shape"],"data_offsets":[offset,offset+size]};offset+=size
    encoded=json.dumps(header,separators=(",",":"),sort_keys=True).encode()
    encoded+=b" "*((-len(encoded))%8)
    digest=hashlib.sha256();target.parent.mkdir(parents=True,exist_ok=True)
    with safe_open(source,framework="pt",device="cpu") as inp, target.open("xb") as out:
        if set(inp.keys())!=set(header):raise RuntimeError("base key inventory mismatch")
        out.write(struct.pack("<Q",len(encoded)));out.write(encoded)
        for i,p in enumerate(ordered):
            w=inp.get_tensor(p["key"])
            if list(w.shape)!=p["shape"] or str(w.dtype)!={"F16":"torch.float16","F32":"torch.float32"}[p["dtype"]]:
                raise RuntimeError("base metadata mismatch")
            patch=fusion._patches.get(p["key"])
            if patch is not None:
                w=local_delta(patch,p).add_(w).to(w.dtype)
                fusion._applied.add(p["key"])
            if not torch.isfinite(w).all():raise RuntimeError("nonfinite fused weight "+p["key"])
            raw=w.contiguous().view(torch.uint8).numpy().tobytes();out.write(raw);digest.update(raw)
            if i%80==0:print(target.parent.name,i,len(ordered),p["key"],flush=True)
        out.flush();os.fsync(out.fileno())
    with safe_open(target,framework="pt",device="cpu") as check:
        assert set(check.keys())==set(header)
        for p in ordered:
            view=check.get_slice(p["key"])
            assert view.get_shape()==p["shape"] and view.get_dtype()==p["dtype"]
    return {"bytes":target.stat().st_size,"payload_sha256":digest.hexdigest(),"sha256":sha256(target)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True);parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--threads",type=int,default=16)
    parser.add_argument("--variant",choices=["fasth3","lightx"],default="fasth3")
    args=parser.parse_args();torch.set_num_threads(args.threads)
    expected_sha=ADAPTER_SHA256;contract=CONTRACT
    if args.variant=="lightx":
        from lightx_h3_adapter import load as load_lightx, SHA256, CONTRACT as LIGHTX_CONTRACT
        expected_sha=SHA256;contract=LIGHTX_CONTRACT
    if args.output.exists():raise SystemExit("Refusing to overwrite existing checkpoint")
    if sha256(args.adapter)!=expected_sha:raise SystemExit("Adapter hash does not match the selected release")
    m=json.loads((args.base/"manifest.json").read_text())
    if m["state"]!="complete" or m["tp_size"]!=8:raise SystemExit("Requires complete TP8 base")
    if "distillation" in m or "adapter_patched_parameters" in m:
        raise SystemExit("Refusing to fuse an already distilled checkpoint")
    fusion=(load_lightx(args.adapter) if args.variant=="lightx" else
            FastH3WeightFusion.from_path(args.adapter,head_dim=128,num_blocks=50,num_refiner_blocks=2))
    if fusion is None or fusion.requires_vsa:raise SystemExit("Requires Dense FastH3 adapter")
    print("adapter verified; patched parameters",len(fusion._patches),flush=True)
    grouped=collections.defaultdict(list)
    for p in m["tensors"]:grouped[p["destination"]].append(p)
    known={p["key"] for p in m["tensors"] if p["component"]=="transformer"}
    if set(fusion._patches)-known:raise RuntimeError("adapter has missing base targets")
    stage=args.output.parent/("."+args.output.name+".build-"+str(os.getpid()));stage.mkdir()
    outputs={}
    for rel,plans in sorted(grouped.items()):
        source=args.base/rel;target=stage/rel
        print("verify source",rel,flush=True)
        if source.stat().st_size!=m["outputs"][rel]["bytes"] or sha256(source)!=m["outputs"][rel]["sha256"]:
            raise RuntimeError("base integrity mismatch "+rel)
        if plans[0]["component"]=="text_encoder":
            target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source.resolve())
            outputs[rel]=m["outputs"][rel]
        else:outputs[rel]=write_fused(source,target,plans,fusion)
    patched=len(fusion._applied);fusion.validate_fully_applied()
    m.update(outputs=outputs,created_unix=time.time(),distillation=contract,
             parent_checkpoint=str(args.base.resolve()),parent_manifest_sha256=sha256(args.base/"manifest.json"),
             adapter_patched_parameters=patched)
    (stage/"manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
    os.rename(stage,args.output)
    print("FUSION_COMPLETE",args.output,flush=True)
if __name__=="__main__":main()

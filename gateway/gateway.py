"""Authenticated public access to the existing local FastH3 video API."""
import json,os,secrets,re
from pathlib import Path
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
KEY_FILE=Path(os.environ.get('H3_PUBLIC_KEY_FILE','/etc/h3/public-api.key'))
BACKEND=os.environ.get('H3_PUBLIC_BACKEND','http://127.0.0.1:51').rstrip('/')
KEY=KEY_FILE.read_text().strip()
if len(KEY)<32:raise RuntimeError('API key too short')
# The server enforces both limits itself; repeating them here refuses the bad
# request before it occupies the single batcher slot, and keeps the public edge
# honest if someone later points it at an older build. Keep the two in sync:
# MINIMAX_H3_MAX_DURATION_SECONDS in the server's constants.py is the source of
# truth, and 4 s is the server's minimum.
MAX_DURATION_SECONDS=float(os.environ.get('H3_PUBLIC_MAX_DURATION','10'))
if not 4<=MAX_DURATION_SECONDS<=10:raise RuntimeError('H3_PUBLIC_MAX_DURATION must be in [4, 10]')
MIN_DURATION_SECONDS=4.0
REFUSED_TASKS={'ref2va'}
def validate_creation(body:bytes,app:FastAPI)->None:
 try:payload=json.loads(body or b'{}')
 except Exception:raise HTTPException(400,'T2VA body must be JSON')
 if not isinstance(payload,dict):raise HTTPException(400,'T2VA body must be a JSON object')
 task=payload.get('task')
 if isinstance(task,str) and task.strip().lower() in REFUSED_TASKS:
  raise HTTPException(400,"task 'ref2va' is not served by this deployment; supported tasks are 'fl2va' and 't2va'")
 target=payload.get('target')
 if target is None:return
 if not isinstance(target,dict):raise HTTPException(400,'target must be an object')
 duration=target.get('duration_seconds')
 if duration is None:return
 try:duration=float(duration)
 except (TypeError,ValueError):raise HTTPException(400,'target.duration_seconds must be a number')
 if not MIN_DURATION_SECONDS<=duration<=MAX_DURATION_SECONDS:
  raise HTTPException(400,f'target.duration_seconds must be in [{MIN_DURATION_SECONDS:g}, {MAX_DURATION_SECONDS:g}], got {duration:g}')
@asynccontextmanager
async def lifespan(app):
 app.state.client=httpx.AsyncClient(timeout=httpx.Timeout(30,connect=3),trust_env=False)
 yield
 await app.state.client.aclose()
app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
@app.get('/health')
async def health(request:Request):
 try:
  r=await request.app.state.client.get(BACKEND+'/health')
  if r.status_code!=200 or r.json().get('status')!='ok':raise RuntimeError('backend not ready')
 except Exception:raise HTTPException(503,'FastH3 backend unavailable')
 return {'status':'ok','service':'fasth3-public-api'}
@app.api_route('/{path:path}',methods=['GET','POST','HEAD'])
async def proxy(path:str,request:Request):
 authorization=request.headers.get('authorization','')
 token=authorization[7:] if authorization.startswith('Bearer ') else ''
 if not secrets.compare_digest(token,KEY):raise HTTPException(401,'Valid Bearer API key required',headers={'WWW-Authenticate':'Bearer'})
 route='/'+path
 allowed=route in ['/v1/models','/v1/videos'] or re.fullmatch(r'/v1/videos/[0-9a-fA-F-]{36}(?:/content)?',route)
 if not allowed:raise HTTPException(404,'Unknown API route')
 if request.method=='POST' and route!='/v1/videos':raise HTTPException(405,'Only video creation accepts POST')
 if request.method=='HEAD' and not route.endswith('/content'):raise HTTPException(405,'HEAD is supported only for content')
 if request.method=='POST' and 'application/json' not in request.headers.get('content-type',''):raise HTTPException(415,'T2VA uses an application/json request')
 body=bytearray()
 async for chunk in request.stream():
  body.extend(chunk)
  if len(body)>2*1024*1024:raise HTTPException(413,'Request body exceeds 2MiB')
 if request.method=='POST' and route=='/v1/videos':validate_creation(bytes(body),request.app)
 headers={k:request.headers[k] for k in ['content-type','accept','range'] if k in request.headers}
 client=request.app.state.client
 try:
  q=client.build_request(request.method,BACKEND+route,params=request.query_params,headers=headers,content=bytes(body))
  r=await client.send(q,stream=True)
 except httpx.HTTPError:raise HTTPException(502,'Backend request failed; reconcile accepted job IDs before retrying creation')
 outgoing={k:v for k,v in r.headers.items() if k.lower() in ['content-type','content-length','content-range','accept-ranges','content-disposition','cache-control']}
 return StreamingResponse(r.aiter_raw(),status_code=r.status_code,headers=outgoing,background=BackgroundTask(r.aclose))


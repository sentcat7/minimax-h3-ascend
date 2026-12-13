# 服务端 API 约定

服务监听 `127.0.0.1:51`（不是 8000）。请求体是**规范 JSON**，不接受的字段会被 400 拒绝，
而不是静默忽略——这一点和很多 OpenAI 风格接口不同。

## 创建任务

```bash
curl -s -X POST http://127.0.0.1:51/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "task": "t2va",
    "prompt": "黄昏的街道，暖色灯光，镜头缓慢推进",
    "conditions": [],
    "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 4.0},
    "seed": 1234,
    "num_inference_steps": 5,
    "flow_shift": 12,
    "audio_flow_shift": 3,
    "enable_cache_dit": false
  }'
# {"id": "8f3c..."}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `task` | 是 | `t2va`（文生视频）或 `fl2va`（首帧/首尾帧） |
| `prompt` | 是 | 文本提示词 |
| `conditions` | 是 | `t2va` 传 `[]`；`fl2va` 传 keyframe 列表 |
| `target.short_edge` | 是 | **只能是 768**；传 480 或其它值会被拒 |
| `target.aspect_ratio` | 是 | `16:9`、`9:16`、`1:1`、`4:3`、`3:4`、`21:9` |
| `target.duration_seconds` | 是 | 4–10 秒，帧数按 24 fps 并向 17n+5 对齐；10 秒实际 243 帧约 10.125 秒 |
| `num_inference_steps` | 否 | 5（极速）/ 10 / 20（默认）/ 50 |
| `flow_shift` / `audio_flow_shift` | 否 | 默认 12 / 3 |
| `enable_cache_dit` | 否 | 默认 false；true 会跳过部分 DiT 步 |
| `seed` | 否 | 不传则随机 |

**会被拒绝的字段**（传了直接 400）：

- `fps`（固定 24）、`num_frames`（由时长推算）、`negative_prompt`、`guidance_scale`。

### 首帧 / 首尾帧

```json
"conditions": [
  {"type": "image",
   "uri": "data:image/png;base64,iVBORw0KG...",
   "role": "keyframe",
   "frame_index": 0}
]
```

- `frame_index: 0` = 首帧；`frame_index: -1` = 尾帧（从末尾数）。
- 首尾帧两个条件同时给就是首尾帧生成。
- 参考图/视频/音频（ref2va）这套部署**不提供**，网关也会直接拒绝 `task: "ref2va"`。

## 查询与下载

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/videos/{id}` | `{"id","status","progress","...}` |
| GET | `/v1/videos/{id}/content` | 生成中返回 404，完成后 200 + `video/mp4` |
| GET | `/v1/models` | 列出可用模型 |
| GET | `/health` | `{"status":"ok"}` |

`status` 只有三种：`queued`、`completed`、`failed`。**没有 `running`**，
`progress` 只有 0 和 100。轮询只能看 `status`，不要等一个渐进的进度条。

任务 ID 只存在于接受请求的那个进程里：服务重启后旧 ID 全部失效（404），
跨机器也不通用——两台 H3 各有自己的任务表，提交和下载必须落在同一台。

## 输出规格

| 比例 | 分辨率 |
|---|---|
| 16:9 | 1344×768 |
| 9:16 | 768×1344 |
| 1:1 | 768×768 |
| 4:3 | 1024×768 |
| 3:4 | 768×1024 |
| 21:9 | 1536×672 |

- 24 fps 固定；4 秒请求实际输出 107 帧 = 4.4583 秒（时长按帧边界对齐）。
- 容器 MP4（H.264），无音频轨（910A 构建默认关掉音频）。

## 公网网关

`gateway/gateway.py` 是可选的薄代理：

- 只放行 `/v1/models`、`/v1/videos`、`/v1/videos/{uuid}`、`/v1/videos/{uuid}/content`。
- 必须带 `Authorization: Bearer <key>`，key 从 `H3_PUBLIC_KEY_FILE` 读，长度 ≥ 32。
- body 上限 2 MiB，拒绝 `ref2va`，时长按 `H3_PUBLIC_MAX_DURATION`（默认且最高 10 秒）校验。
- 服务端自己也会校验时长；网关重复校验是为了在占住唯一批次槽之前就拒掉坏请求。

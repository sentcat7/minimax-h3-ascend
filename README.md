# MiniMax-H3 on Ascend 910A

已部署到在线测试站：[infra.starblooming.cn](https://infra.starblooming.cn/)，**试用至 2026 年 12 月 31 日**。

## 写在前面

之前主要做 NVIDIA 上的推理优化，最近也开始折腾国产卡。机缘巧合接触到一批 910A 老轱辘棒子机器，能用就尽量用起来，总比闲着吃灰强。陆续部署了 Qwen-Image 和 MiniMax-H3，踩过的坑也顺手记下来，给有需要的朋友参考。

不限 910A，有其他国产卡，或者有适配、部署方面的需求，也欢迎来聊。

- 微信：`ff593391`（备注 GitHub 或国产卡交流）
- 邮箱：[sentcat@163.com](mailto:sentcat@163.com)
- 使用问题和 Bug 可以直接提 Issue，记得附上环境信息和脱敏日志，不要上传密码、密钥或客户素材。

## 相关项目

- [qwen-image-ascend](https://github.com/sentcat7/qwen-image-ascend)：Qwen-Image 2.1 在昇腾 910A 上的图片生成与参考图编辑适配。

---

本仓库整理 MiniMax-H3 在昇腾 910A 上的适配与运行方法，基于 SGLang diffusion 路径，重点记录 910A 所需的算子适配、精度处理、TP8 推理和编译缓存等问题。

**这个仓库不是"下载即用"**：模型权重、SGLang 源码、两个自定义算子包都不随仓库分发。
仓库提供的是把它们拼起来的那一层——补丁、启动脚本、看门狗、接口约定和实测数据。

## 仓库给什么

| 内容 | 说明 |
|---|---|
| `legacy910/python/...` | 910A 适配层源码：attention 后端、NUMA 亲和、rank 工作追踪、失败协议、TP8 manifest 加载 |
| `legacy910/scripts/apply_legacy910_patches.py` | 把上面这些拷进 SGLang 树并改写引用（可重复执行） |
| `legacy910/custom_ops/` | 两个自定义算子的构建脚本与 OPP 描述（TIK flash-attention、modulation） |
| `launch/` | 启动、预热、看门狗、NPU 清理 |
| `gateway/` | 可选的公网入口（Bearer key、路由白名单、body 上限） |
| `docs/API.md` | 服务端真实的请求/响应约定（含那些"看起来能传但会被拒"的字段） |

## 前置条件

| 项 | 要求 |
|---|---|
| 卡 | 8 × Ascend 910A，32 GB HBM/卡；`npu-smi` 会显示 `Ascend910B`，那是驱动族串 |
| 驱动/CANN | CANN 9.1.0 |
| SGLang | 带 `multimodal_gen` 的版本（fork）。运行来源为本地 editable fork，当前无法追溯可公开获取的精确 commit；复现缺口与已核实指纹见 [依赖来源](docs/DEPENDENCY_PROVENANCE.md)，不能直接替换为任意上游版本 |
| 权重 | MiniMax-H3 TP8 fp16 checkpoint，**需自行获取**，不随仓库分发 |
| 主机内存 | ≥ 512 GB（TP8 权重 + 全 rank 常驻） |
| 自定义算子 | `legacy910/custom_ops` 里的两个 OPP 包需要在目标机编译安装 |

## 部署步骤

```bash
# 0) 统一目录布局：legacy910/ 里的脚本按 /data/h3 写死，把该路径指到你的安装目录
sudo H3_HOME=/opt/h3 ./launch/link-data-layout.sh

# 1) 放好 SGLang 与权重（路径可改，用环境变量覆盖）
export H3_HOME=/opt/h3
export H3_SGLANG_DIR=$H3_HOME/src/minimax-h3-legacy-ascend910/vendor/sglang
#    权重放到 $H3_HOME/checkpoints/MiniMax-H3-tp8-fp16-v3

# 2) 获取固定版本的 acctransformer 并打补丁（幂等，可重复执行）
git submodule update --init third_party/acctransformer
python3 legacy910/scripts/apply_legacy910_patches.py

# 3) 编译两个自定义算子（按 custom_ops/*/README.md）
bash legacy910/custom_ops/ascend910_k1/install_tik_opp.sh
# modulation 算子（FL2VA 默认启用）：
bash legacy910/experiments/ascend910_modulation_tik/install_production_isolated_opp.sh /data/h3/opp-experiments/h3-modulation-production-r3
cd legacy910/experiments/ascend910_modulation_tik && python production_setup.py build_ext --inplace && cd -

# 4) 启动
sudo cp deploy/h3-server.service /etc/systemd/system/
sudo mkdir -p /etc/h3 && sudo cp /dev/null /etc/h3/h3.env   # 可写 H3_* 调参
sudo systemctl enable --now h3-server
curl -s http://127.0.0.1:51/health
```

不加 systemd 时直接跑 `bash launch/start-h3.sh`（会先起服务再预热文本长度桶）。

`third_party/acctransformer` 是公开仓库 https://github.com/mindspore-ai/acctransformer 的固定提交 `1ed103dc579219d580ed2168623489ad9b25ce8b`（见 `.gitmodules`）。`modulation` 算子源码与构建脚本在 `legacy910/experiments/ascend910_modulation_tik/`，上面第 3 步会生成隔离 OPP 与 Python 扩展；`serve_tp8_legacy910.sh` 默认从该目录加载库和 OPP，可用 `H3_ASCEND910_MODULATION_LIBRARY`、`H3_ASCEND910_MODULATION_OPP_ROOT` 覆盖。启动地址默认 `127.0.0.1:51`，可用 `H3_SERVER_HOST`、`H3_SERVER_PORT` 覆盖；权重路径默认 `/data/model/MiniMax-H3`，可用 `H3_MODEL` 覆盖。

> **关于 `/data/h3`**：`legacy910/` 里的脚本是在 `/data/h3` 这个布局下写的，
> 里面直接引用了该路径的源码、权重、日志和算子缓存。`launch/link-data-layout.sh`
> 用符号链接把 `/data/h3` 指到你的安装目录，这样不用改那 150 多处引用。
> 如果你本来就把东西放在 `/data/h3`，直接 `H3_HOME=/data/h3` 即可，不需要这个脚本。

## 为什么需要这些脚本，而不是一条 sglang 命令

- **文本/DiT 形状编译**：每种新的文本长度都要编译一次注意力算子图，第一次请求会多等
  一两分钟。`H3_TE_BUCKET` 把 token 长度补齐到 64 的倍数，`H3_PREWARM_LENS` 在启动时
  把常用长度先跑一遍，用户才看不到那个尖峰。
- **算子缓存要持久化**。`ACL_OP_COMPILER_CACHE_DIR` 指到一个不随重启清空的目录，
  否则每次重启都重新编译。
- **systemd 会杀掉在跑的任务**。预热脚本 `setsid nohup ... &` 后自己退出，systemd 会认为
  主进程结束，触发 `Restart=always` + `ExecStartPre` 的 NPU 清理，把正在处理的请求一起带走。
  所以单元的 `ExecStart` 必须是 `service-wrapper.sh`，它的生命周期等于服务本身。
- **显存被踩坏时 `/health` 仍然是 200**。日志里出现 `index_copy_(): index ... is out of
  bounds` 之后，进程活着但每个请求 11 秒内失败，只能重启。看门狗同时盯进程、health 和
  这行日志签名。

## 接口与限制

服务在 `127.0.0.1:51`，规范 JSON 见 [`docs/API.md`](docs/API.md)。要记住的限制：

- 短边**只能是 768**（480p 不被接受），24 fps 固定，时长 4–10 秒。
- 状态只有 `queued → completed/failed`，没有进度，`progress` 只有 0 和 100。
- 任务存在进程内存里；服务重启后旧任务 ID 查不到，必须自己重新提交。
- `fl2va`（带首帧/尾帧）比 `t2va` 慢 5–7 倍。

## 性能（910A，8 卡 TP8）

| 场景 | 耗时 | 峰值 HBM |
|---|---|---|
| T2VA 4 s / 5 步 | 153 s | 20.5 GB |
| T2VA 4 s / 20 步 | 262 s | — |
| FL2VA 首帧 / 5 步 | 757 s | — |
| FL2VA 首尾帧 / 5 步 | 1148 s | — |

更多（时长对耗时的影响、重启恢复时间、显存踩坏案例）见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

## 目录

```
legacy910/            910A 适配层、补丁应用器、自定义算子
launch/               启动、预热、看门狗、NPU 清理
gateway/              可选公网入口
deploy/               systemd 单元
docs/                 API 约定与实测数据
```

## 许可

本项目是第三方部署集成，与 MiniMax 官方无关。

自有代码 Apache-2.0，见 `LICENSE`。上游 SGLang（Apache-2.0）、PyTorch/torch_npu、
CANN（华为专有，需自行安装）、MiniMax-H3 权重（按模型方许可，不随仓库分发）见 `NOTICE`。
发布前请确认你持有将本集成公开的权利。

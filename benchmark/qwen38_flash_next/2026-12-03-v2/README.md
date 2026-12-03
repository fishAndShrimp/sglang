# 在 A3 上接入 Qwen3.8-Flash-Next V2

V2 沿用 12 月 2 日交接版的算子、数据集和官方测速客户端。已有那套环境时，只需准备 V2 框架，改用本目录的启动脚本。脚本已开启共享专家双流（`SGLANG_NPU_USE_MULTI_STREAM=1`），并去掉了旧版的分阶段 MoE 和贪心 verify 分片开关。

| 组件 | 本版对应的代码 |
|---|---|
| SGLang | [`c218ae4a78`](https://github.com/fishAndShrimp/sglang/commit/c218ae4a78a272397eb9feaef1b6a27bc256a4fb)，另加下文的一行双流补丁 |
| sgl-kernel-npu | [`2415c348f5`](https://github.com/sgl-project/sgl-kernel-npu/commit/2415c348f5b1dbbd603acc07a42e19c150e2175b)，A3、CANN 9.2.0，GBSA 支持 D256。已有这版可直接复用；首次安装见[上一级说明](../README.md)中的“获取、编译并安装配套算子”。 |

## 准备 V2 框架

首次使用时，先下载带启动脚本和数据集的交接分支。已有该分支时，更新到包含本目录的提交即可。

```bash
git clone --depth 1 --branch repro/qwen38-flash-next-a3 https://github.com/fishAndShrimp/sglang.git sglang-repro
cd sglang-repro
```

以下命令都从交接仓根目录运行。把 V2 框架单独放在旁边的 `sglang-v2/`，这样脚本和数据集始终在当前目录，服务从旁边加载 V2。

```bash
git fetch --depth 1 https://github.com/fishAndShrimp/sglang.git c218ae4a78a272397eb9feaef1b6a27bc256a4fb
git worktree add ../sglang-v2 c218ae4a78a272397eb9feaef1b6a27bc256a4fb
git -C ../sglang-v2 apply - < benchmark/qwen38_flash_next/2026-12-03-v2/empty-dp-shared-stream.patch
```

补丁只需应用一次。TP16 有两个 attention 组。例如预热只发一条请求时，另一个组可能拿到零行。补丁让空组跳过共享专家双流，避免等待一条没有启动的流。TP16 双流实测使用了这行修复。

## 启动服务

在服务端和测速端两个终端中，都进入交接仓根目录，运行以下两行。把 `MODEL_PATH` 换成实际权重目录。

```bash
export PYTHONPATH="$(realpath ../sglang-v2/python)${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/path/to/Qwen3.8-Flash-Next
```

**TP8 / EP8。** 选 8 个空闲 die，32、64、96 并发共用同一套启动参数。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash benchmark/qwen38_flash_next/2026-12-03-v2/serve_tp8.sh
```

**TP16 / EP16 / attention DP2。** 选 16 个空闲 die。32 并发用默认的全局 prefill 分块 32768。测 64 或 96 并发时先停止服务，再用 49152 重启。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
bash benchmark/qwen38_flash_next/2026-12-03-v2/serve_tp16.sh
# 改测 64 或 96 并发时
# CHUNKED_PREFILL_SIZE=49152 bash benchmark/qwen38_flash_next/2026-12-03-v2/serve_tp16.sh
```

## 用同一批输入测速

在测速端运行 `python3 benchmark/qwen38_flash_next/unpack_mixed.py` 解包数据，已解包可跳过。然后按[上一级说明的官方客户端示例](../README.md#用-sglang-官方客户端测速)定义 `bench` 并运行 `bench warmD 1 warmup.jsonl` 预热。

测 A032 时，TP8 用 `bench A 32 tp8-v2-A032.jsonl`，TP16 用 `bench tp16/A032 32 tp16-v2-A032.jsonl`。后者给两个 attention 组各分配 16 条请求。两种拓扑都应完成 32 条，合计输入 343220 token、输出 131072 token。上一级说明中的性能和精度数字测于 12 月 1 日版。

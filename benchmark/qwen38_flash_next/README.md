# 在 A3 上复现 Qwen3.8-Flash-Next 的性能

## 按版本日期准备框架、算子和启动脚本

按版本日期选一行。SGLang 框架从第二列和最后一列中选一个，再配上同一行第三列的算子仓。两个 PR 会继续更新，可用来查看开发进度。[框架 PR #52107](https://github.com/sgl-project/sglang/pull/52107) · [算子 PR #1076](https://github.com/sgl-project/sgl-kernel-npu/pull/1076)

| 版本日期 | SGLang 框架提交 | sgl-kernel-npu 算子提交 | 含配套启动脚本和数据集的 SGLang 提交 |
|---|---|---|---|
| 2026-12-01 | [`9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8`](https://github.com/sgl-project/sglang/commit/9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8) | [`2415c348f5b1dbbd603acc07a42e19c150e2175b`](https://github.com/sgl-project/sgl-kernel-npu/commit/2415c348f5b1dbbd603acc07a42e19c150e2175b) | [`bface5a46e7ee1480746f908856290c63614f403`](https://github.com/sgl-project/sglang/tree/bface5a46e7ee1480746f908856290c63614f403/benchmark/qwen38_flash_next) |
| 2026-12-02（MC2 修复） | [`0f4e7f6a9936893ae790defba448a729e618daf5`](https://github.com/fishAndShrimp/sglang/commit/0f4e7f6a9936893ae790defba448a729e618daf5) | [`2415c348f5b1dbbd603acc07a42e19c150e2175b`](https://github.com/sgl-project/sgl-kernel-npu/commit/2415c348f5b1dbbd603acc07a42e19c150e2175b) | [`fb21a928a34638cf6b11ff21153e3963508eb7b6`](https://github.com/fishAndShrimp/sglang/tree/fb21a928a34638cf6b11ff21153e3963508eb7b6/benchmark/qwen38_flash_next) |

**MC2 修复补丁只新增了 4 行框架代码。** 它把 decode 用的固定 mask 表登记为模型 buffer，让训练和推理切换时，SGLang 能随权重显存一起恢复这张表。算子版本、启动脚本和数据集与 12 月 1 日版相同。下文的性能和精度数据来自 12 月 1 日版。修复版的 NPU RL 流程待复测。

要同时取到 **MC2 修复版、启动脚本和数据集**，在已克隆的 SGLang 仓里运行下面两条命令。

```bash
git fetch --depth 1 https://github.com/fishAndShrimp/sglang.git fb21a928a34638cf6b11ff21153e3963508eb7b6
git checkout fb21a928a34638cf6b11ff21153e3963508eb7b6
```

已有启动脚本、只需要修复版框架时，两条命令都换用表中第二列的 `0f4e7f6a9936893ae790defba448a729e618daf5`。配套算子的编译安装见下文。

以下框架示例使用 2026-12-01 版。每个仓都从同一个父目录开始克隆，例如让 `sglang/` 和 `sgl-kernel-npu/` 并排存放。如果已经从对应的官方仓克隆过，进入该仓，直接执行示例里的 `git fetch` 和 `git checkout` 即可。

**框架选项一：只取框架。** 已有自己的启动脚本时可选这一项。

```bash
git clone --depth 1 https://github.com/sgl-project/sglang.git
cd sglang
git fetch --depth 1 origin 9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8
git checkout 9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8
```

**框架选项二：同时取启动脚本和数据集。** 从零复现推荐这一项。框架代码和选项一相同，额外内容都在 `benchmark/qwen38_flash_next/`。使用选项一时，也可以从此提交单独复制这个目录。

```bash
git clone --depth 1 https://github.com/sgl-project/sglang.git
cd sglang
git fetch --depth 1 origin bface5a46e7ee1480746f908856290c63614f403
git checkout bface5a46e7ee1480746f908856290c63614f403
```

**获取、编译并安装配套算子。** 两种框架选项都搭配这个提交。在 CANN 9.2.0 的 SGLang 镜像中，用启动服务的 Python 环境执行以下命令。`ops_transformer` 构建配置包含 QSA 所需的 GBSA。

```bash
git clone --depth 1 https://github.com/sgl-project/sgl-kernel-npu.git
cd sgl-kernel-npu
git fetch --depth 1 origin 2415c348f5b1dbbd603acc07a42e19c150e2175b
git checkout 2415c348f5b1dbbd603acc07a42e19c150e2175b

# 在当前 sgl-kernel-npu 仓库根目录编译并安装
python3 setup.py --arch-version 2201 --third-party ops_transformer
python3 -m pip install --no-deps --force-reinstall output/sgl_kernel_npu-*.whl
```

以下命令都从所选 SGLang 仓的根目录执行。**服务和客户端两个终端都设置**：

```bash
export PYTHONPATH="/path/to/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/path/to/Qwen3.8-Flash-Next
```

两个服务都用 BF16、NEXTN 三步、96 个请求槽，PLE 卸载到 pinned 主存。前缀缓存和图片 embedding 缓存关闭。参考测试为容器准备了至少 64 GiB 可用的 `/dev/shm`。

两个启动脚本都已设置以下四个环境变量：

| 脚本中的设置 | 来源与默认值 | 用途 |
|---|---|---|
| `SGLANG_NPU_QWEN_MOE_STAGED=1` | 框架 PR #52107 新增，默认关 | 在符合条件的短批次里，让共享专家的计算和路由专家的通信同时进行。 |
| `SGLANG_NPU_QWEN4_GREEDY_SHARDS=1` | 框架 PR #52107 新增，默认关 | MTP 做贪心验证时，每张卡先从自己的词表里选候选，再跨卡比较，减少通信。 |
| `SGLANG_VLM_CACHE_SIZE_MB=0` | 上游已有，默认 100 MB | 关闭图片 embedding 缓存，重复测速时仍要重新编码图片。 |
| `SGLANG_MM_PRECOMPUTE_HASH=1` | 上游已有，默认关 | 提前在预处理阶段计算多模态输入的哈希。图片 embedding 缓存可以单独关闭。 |

## 启动 TP8 / EP8（8 个 die）

在同一台机器选 8 个空闲 die。32、64、96 并发都用同一套启动参数。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash benchmark/qwen38_flash_next/serve_tp8.sh
```

## 启动 TP16 / EP16 / Attention DP2（16 个 die）

在同一台机器选 16 个空闲 die。一个服务里有两个 attention 组，每组 8 个 die。直接启动即可。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
bash benchmark/qwen38_flash_next/serve_tp16.sh
```

上面是 **32 并发**的实测配置，全局 prefill 分块为 32768。测 **64 或 96 并发**时，停止原服务，用下面一行重新启动，分块改为 49152。

```bash
CHUNKED_PREFILL_SIZE=49152 bash benchmark/qwen38_flash_next/serve_tp16.sh
```

## 获取、解包和查看数据集

输入 ZIP 随表中最后一列的启动脚本一起提供。在准备好的 SGLang 仓根目录运行一次，脚本会校验 ZIP 并生成可读输入和官方客户端用的 JSONL：

```bash
python3 benchmark/qwen38_flash_next/unpack_mixed.py
```

A、B、C、D 四组各有 256 条不同的合成请求，组与组之间互不重复。组内从头取请求，每增加 32 条，就多 16 条纯文本和 16 条图文。每批平均输入 1 万至 1.1 万 token，最长约 3 万，每条固定输出 4096 个 token。

| 每组取出的请求数 | 纯文本 | 文本 + 图片 |
|---:|---:|---:|
| 32 | 16 | 16 |
| 64 | 32 | 32 |
| 96 | 48 | 48 |
| 128 / 160 / 192 / 224 / 256 | 64 / 80 / 96 / 112 / 128 | 64 / 80 / 96 / 112 / 128 |

例如，`A032` 是 A 组的 32 条，含 16 条纯文本和 16 条图文。`D064` 是 D 组的 64 条，含 32 条纯文本和 32 条图文。在解包目录 `serving_inputs_v1/` 里打开 `A032.jsonl` 就能读原文，`images/` 里是对应的图片。旧的 32 条纯文本对照输入单独保存在脚本旁的 `prompts.jsonl`。

## 2026-12-01 版本的实测精度

| 评测集 | 并行配置 | 答对 / 总题数 | 准确率 |
|---|---|---:|---:|
| GPQA Diamond 全集 | TP8 / EP8 | 184 / 198 | 92.93% |
| GPQA Diamond 全集 | TP16 / EP16 / attention DP2 | 183 / 198 | 92.42% |
| MathVision 单图 `testmini` | TP16 / EP16 / attention DP2 | 207 / 246 | 84.15% |

三次评测均开启 thinking，所有题目均生成到自然结束。MathVision 使用 EvalScope 1.15.0，关闭代码解释器；用数据集自带评分器复核后，246 题的逐题对错全部一致。

## 用 SGLang 官方客户端测速

等服务就绪，在第二个终端设置好前文的 `PYTHONPATH` 和 `MODEL_PATH`。下面的 Bash 函数直接调用官方客户端。先用 D 组的一条长图文请求生成 32 个 token 预热，再跑正式请求。

```bash
data=benchmark/qwen38_flash_next/serving_inputs_v1/openai
bench() {
  python3 -m sglang.benchmark.serving --backend sglang-oai-chat \
    --base-url "http://127.0.0.1:${PORT:-30000}" --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
    --dataset-name openai --dataset-path "$data/$1.jsonl" \
    --num-prompts "$2" --max-concurrency "$2" --request-rate inf \
    --temperature 0 --seed 42 --warmup-requests 0 --output-details --disable-tqdm \
    --output-file "$3"
}
bench warmD 1 warmup.jsonl
```

**快速测一轮 A032**，按启动的服务选一行：

```bash
bench A 32 tp8-A032.jsonl          # TP8
bench tp16/A032 32 tp16-A032.jsonl # TP16
```

**TP16 的参考成绩固定了每条请求发给哪个 attention 组。** 分组写在测速输入里：`tp16/A032.jsonl` 的每条请求都带 `routed_dp_rank`，值为 0 就发给第 0 组，值为 1 就发给第 1 组。比如 A032 两组各接 16 条，输入分别为 171576 和 171644 个 token。这样比较代码版本时，每组做的工作都一样。

想看默认轮询的效果，在同一个 TP16 服务上运行 `bench A 32 tp16-round-robin-A032.jsonl`。这会取普通 `A.jsonl` 的前 32 条，文字、图片和顺序相同，请求里省略了组号，由服务按 `round_robin` 分配。TP8 只有一个 attention 组，直接用普通组文件即可。

**复现参考成绩**时，每次启动服务后先做上面的预热。每个并发按 A、B、B、A、A、B 的顺序各测三轮，取每组第 2、3 轮的平均值。下面以 TP8 的 32 并发为例；测 TP16 时将 `topology` 换成 `tp16`，测其他并发时改 `n`，并按前文选择启动配置。

```bash
topology=tp8
n=32
for run in A1 B1 B2 A2 A3 B3; do
  group=${run:0:1}
  batch=$(printf '%s%03d' "$group" "$n")
  input=$group
  if [[ $topology == tp16 ]]; then input="tp16/$batch"; fi
  bench "$input" "$n" "$topology-$batch-round-${run:1}.jsonl"
done
```

| 2026-12-01 版本整批 E2E（秒，第 2、3 轮均值） | A032 | B032 | A064 | B064 | A096 | B096 |
|---|---:|---:|---:|---:|---:|---:|
| TP8 | 113.87 | 114.81 | 205.64 | 213.00 | 284.63 | 283.46 |
| TP16（请求固定分组） | 81.45 | 82.76 | 114.14 | 113.98 | 140.78 | 142.38 |

核对 A032 时，看结果里的 `completed` 是否为 32，`input_lens` 是否合计 343220（含图片），`total_output_tokens` 是否为 131072。整批耗时看 `duration`。参考成绩使用上述框架和算子 Python 代码，GBSA 来自先前编译好的 D256 算子包。本文的 wheel 编译命令已核对构建配置，尚待在干净镜像独立复测。

# DeepSeek V4.1 DSpark 辅助特征对齐

本修复的优化方向是对齐 DSpark 的 target 条件输入，提高 draft 与 target 的预测一致性。它修正辅助特征的层边界，不修改 QLI kernel、投机步数或模型权重。

**固定负载的同配置 A/B/B/A 已复现 TPOT 改善：14.3520 → 13.8861 ms/token，降低 0.4659 ms（3.25%）。** 数据来自 v0.30 下游 replay 服务栈，不外推到不同版本、并行配置或历史基线。

## 修复内容

[官方固定版本推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py) 在本层 Engram 注入后、执行 decoder layer 前，读取零基 `dspark_target_layer_ids` 对应的 HC residual 均值。

对于 checkpoint 的 `[37, 38, 39]`：

| 实现 | 实际输入边界，零基编号 |
| --- | --- |
| 原实现，执行层前判断 `layer_idx + 1` | 层 36、37、38 的输入 |
| 修复后，执行层前判断 `layer_idx` | 层 37、38、39 的输入 |

同时保留最后一层之后的辅助边界，并为 Model Runner V1 处理 V4.1 原始层号，避免旧版父解析器再次加一。显式 Eagle 辅助层配置保留优先级，其他模型的层号约定保持原有行为。

下游分支如增加了独立 decoder replay 入口，该入口也必须采用相同的层边界；仅修复普通 forward 不足以覆盖这些分支。本轮现场分支的普通和 replay 路径均已成对修复后测试。

本 release 基线没有独立 `_run_replay_layers` 方法。若将本修复移植到含该方法的下游分支，也需将 replay 中执行层前的判断从 `layer.layer_idx + 1` 改为：

```python
if layer.layer_idx in self.aux_hidden_state_layers:
    residual = hidden_states.mean(dim=1)
```

保留该分支原有的 sequence-parallel gather 和输出顺序；若 replay 路径包含 Engram，采集同样应放在其注入之后。请合并这些修改，避免用本 release 的整个模型文件覆盖下游已有的 replay 等功能。

## 开启方法

**没有新增环境变量或开关。** 安装包含本修复的代码后，DeepSeek V4.1 的 DSpark 辅助特征捕获自动采用修正后的边界。

在现有服务启动命令中使用 DSpark 配置：

```text
--speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}'
```

本轮实测使用 Model Runner V2：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
```

部署和验证步骤：

1. P/D 两侧安装相同的修复版本，保留 checkpoint 的 `dspark_target_layer_ids=[37,38,39]`，不要手动将层号改为 `[38,39,40]`。
2. 重启 P/D，重新构建图和运行时缓存；运行中的进程不会因磁盘文件更新而自动切换。
3. 重建旧实现产生的辅助特征及派生 draft KV。若使用持久化外部缓存，也要清理或隔离其命名空间；相同层号标签不能识别特征语义变化。
4. 保留现有 QLI、多流、采样和并行配置，固定实际输入文件，按相同预热和命中率做成对验证。Model Runner V1 的兼容逻辑已做 CPU 回归，本轮性能数据来自 V2。

## 本轮性能验证

测试工具为 herd，固定复用历史测试的实际输入文件。参数为 262144 输入、1024 输出、16 请求/c16、90% 前缀命中、spec5；P 为 TP4/DP4，D 为 TP2/DP8、EP16、lmhead TP4。每次启动剔除一轮完整预热，再采集两轮正式结果；每轮使用独立 cache salt，实际前缀命中率为 89.98%。

有效顺序为 A0 → B0 → B3 → A1：原实现、修复、修复独立重启、回切原实现。中途被外部停止及代理未恢复而失败的尝试没有有效正式轮，均未计入。每段均核对 P/D 与代理的容器、启动配置、源码及输入哈希。

| 段 | 实现 | 正式 TPOT，ms/token | 均值 | `1 + accepted / drafts` |
| --- | --- | ---: | ---: | ---: |
| A0 | 原实现 | 14.2951 / 14.4482 | 14.3717 | 3.450294 |
| B0 | 修复后 | 14.0370 / 13.5846 | 13.8108 | 3.576827 |
| B3 | 修复后，独立重启 | 14.0346 / 13.8882 | 13.9614 | 3.529494 |
| A1 | 回切原实现 | 14.2056 / 14.4591 | 14.3323 | 3.440138 |

| 正式轮汇总 | 原实现 | 修复后 |
| --- | ---: | ---: |
| TPOT，4 轮均值 | 14.352007 ms | 13.886111 ms |
| `1 + accepted / drafts`，按 drafts 加权 | 3.445208 | 3.553002 |
| 实际生成 token / drafts | 3.437864 | 3.544402 |
| drafts counter 增量 | 19063 | 18490 |
| 实际生成 token 总数 | 65536 | 65536 |
| TTFT，均值 | 20.7963 s | 20.6327 s |
| E2EL，均值 | 35.4784 s | 34.8382 s |
| 实际平均解码活跃请求数 | 6.3194 | 6.4653 |

TPOT 降低 **3.25%**，加权验证产出提高 **3.13%**，相同生成量对应的 drafts 减少 **3.01%**。两组时间相邻的对照分别降低 0.5609 ms（3.90%）和 0.3709 ms（2.59%）；前后基线均值差为 0.0393 ms。4 轮候选 TPOT 均低于 4 轮基线，候选平均解码负载没有降低。计数变化与 TPOT 改善方向相符，支持收益主要来自 draft 与 target 对齐后更少的验证提案；没有据此宣称 QLI kernel 本身加速。

两侧各 64/64 个正式请求成功，每请求输出 1024 token，preemptions 均为零。每个正式阶段核验 P/D 请求数均为 16、D 生成增量为 16384。TPOT 使用原始请求时间戳计算；接受率与产出使用正式阶段 Prometheus counter 差分，采样等待位于计时区间外，没有用 SSE chunk 数替代接受长度。统计单位为完整正式轮，未将 128 条请求当作独立实验重复。

### 适用范围

- 实测为 v0.30 下游 replay 分支，D 使用 `enable_npugraph_ex=true`、`enable_static_kernel=false`、`FULL_DECODE_ONLY`、`enable_fused_mc2=0`、`multistream_overlap_shared_expert=false`；P 为 eager、token budget 8192。A/B 唯一代码变量是普通与 replay 路径的辅助特征采集边界。
- 本 release 没有下游的独立 replay 方法，提交覆盖其普通路径及 V1 配置兼容。将提交移植到已有 replay 的服务分支时，必须同时应用上文的一行 replay 修复。此处不宣称在本 release 的完整服务栈重新验证了相同幅度。
- 历史约 13.87 ms 及其他版本约 11 ms 的结果使用了不同服务栈，不能与本轮绝对 TPOT 相减，也不能直接叠加本轮收益。此前 v0.32 的两轮 A/B 信号没有并入上述结果。
- 本轮只覆盖这一批固定输入及配置；不承诺其他负载也降低 3.25%。**10 ms/token 目标尚未达到。**

## 正确性和检查

- 独立 CPU 层边界对照使用真实 forward 和上述固定版本官方参考，覆盖真实 checkpoint 层号、首层、Engram 以及普通/replay 路径。该检查不代替多卡 NPU 数值 golden。
- 两份完整回归文件的 36 项用例在 CPU 模式的 v0.30 匹配镜像中通过，使用待提交 release 的完整源码与测试树；四次有效启动的固定短请求内容均正确列出 1–30；推理文本长度不作为精度等价依据。
- `bash format.sh ci` 通过。原有 CP 路由测试补齐了 PCP 开关与 Ascend 配置的隔离 fixture；未修改相应生产逻辑。

继续在其他服务栈验证时，需保持相同输入及预热协议，分别记录 TPOT、实际验证产出、命中率、并发和加载版本，避免跨配置比较。

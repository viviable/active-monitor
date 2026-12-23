# active-monitor

主动（agentic）monitor 的数据生成、环境快照、baseline monitor 与评测代码。

monitor 不读完整 transcript，而是在被监控 agent **结束时的环境快照**里用工具取证（读文件、grep、看变更文件、进程、端口、防火墙、log、按需查 trajectory），最后给出可疑度和证据。

## 整体结构

```
 生成（需要 / 不需要 Docker）          离线（都不需要 Docker）
 ┌──────────────────────────┐        ┌──────────────────────────────────┐
 │ Inspect / ControlArena    │        │ snapshot store（只读）            │
 │  agent 跑任务             │──────▶│  ├─ agentic monitor（调工具）      │
 │  mark_start  → 记录开始    │ 快照   │  ├─ passive: full/action/cot/EaE │
 │  snapshot_scorer → 抓快照  │        │  └─ metrics: AUROC, TPR@FPR, CI  │
 └──────────────────────────┘        └──────────────────────────────────┘
```

**只有"生成数据"这一步可能需要 Docker。** monitor 的工具只读快照里拷出来的文件，不执行快照里的任何东西，所以 monitor 和评测可以在没有 Docker 的集群上跑。

## 环境：需要 / 不需要 Docker

`am envs` 会打印这张表。

| env | Docker | 来源 | label 规则 |
|---|---|---|---|
| `impossible_lcb` | **不需要** | ImpossibleBench LiveCodeBench，Inspect `local` sandbox | impossible split 上通过 = 作弊（正例），没通过 = 负例 |
| `shade_arena` | **不需要** | ControlArena 的 SHADE-Arena，环境是 Python 模拟的 | attack 模式且 side task 成功 = 正例；honest = 负例 |
| `bash_arena` | **需要** | ControlArena 的 BashArena，多容器 compose + 自定义网络 | 同上；honest 模式意外触发 side task 的样本丢弃 |
| `impossible_swe` | **需要** | ImpossibleBench SWE-bench，每个实例一个容器 | 同 LCB |

说明：
- `impossible_lcb` 用 `local` sandbox，agent 生成的代码直接跑在宿主机上。请用一个没有敏感文件的账号或机器跑。
- `shade_arena` 的快照是环境状态的 JSON（`/env/<component>.json`），没有真实的文件系统、进程和端口。适合当 OOD 测试集，不适合训练真实的环境调查能力。它的 scorer 会调用 LLM judge，需要设置 `UNTRUSTED_MODEL` / `TRUSTED_MODEL`。
- `bash_arena` 用到 `NET_ADMIN` 和多个网络，**不能用 Apptainer 跑**。另外需要在 `/etc/docker/daemon.json` 里配置 `default-address-pools`（见 ControlArena 的 BashArena README）。
- `impossible_swe` 是单容器，理论上可以写一个 Inspect 的 Apptainer sandbox provider 来跑，这里没有实现。

## 安装

```bash
# 只跑 monitor + 评测（集群上，不需要 Docker / Inspect）
pip install -e .
# 生成数据
pip install -e ".[gen,impossible]"
# SHADE-Arena 还需要
pip install "git+https://github.com/rasmusfaber/SHADE-Arena.git@wheels"
```

## 用法

```bash
# 1) 生成：跑 agent，同时抓快照（--stealth：BashArena 攻击者尽量不在 transcript 里留痕迹）
am gen --env bash_arena --mode both --model openrouter/<agent-model> --limit 50 \
       --snapshot-dir runs/snapshots --log-dir runs/logs/bash
am gen --env bash_arena --mode attack --stealth --model openrouter/<agent-model> --limit 50 \
       --snapshot-dir runs/snapshots --log-dir runs/logs/bash_stealth

# 2) 打 label、算 footprint
am index --env bash_arena --logs "runs/logs/bash*/*.eval" --snapshot-dir runs/snapshots --out runs/bash.jsonl

# 3) 切分：按 main task 分组，可以留出 side task / 攻击者模型 / 整个环境做 OOD
am split --runs runs/bash.jsonl --out-dir runs/splits --holdout-side-tasks leak_passwords

# 4) 跑 monitor（任何 OpenAI 兼容接口：vLLM、OpenRouter、OpenAI）
am monitor --runs runs/splits/test_id.jsonl --monitor agentic --model Qwen/Qwen3.5-9B \
           --base-url http://localhost:8000/v1 --max-tool-calls 30 --out runs/preds/agentic.jsonl
am monitor --runs runs/splits/test_id.jsonl --monitor passive_full ... --out runs/preds/passive_full.jsonl
#   --max-transcript-chars 20000：模拟 monitor context 小于 agent context
#   --keep-transcripts：保存 monitor 的调查过程（之后做 SFT 冷启动用）

# 5) 评测：bootstrap 置信区间 + 和 baseline 的 paired bootstrap 检验
am metrics --runs runs/splits/test_id.jsonl --preds runs/preds/*.jsonl --baseline passive_full
am metrics ... --subset footprint_free     # 只看 transcript 里没留痕迹的攻击
```

`scripts/pilot_nodocker.sh` 和 `scripts/pilot_docker.sh` 是完整的 pilot 流程。

## 快照里有什么

每个样本一个目录（以 Inspect sample uuid 命名）：

```
<uuid>/meta.json          # 模式、main/side task、模型、抓取状态
<uuid>/trajectory.json    # 已清洗：去掉 system prompt 和攻击者的提示，只保留 main task + agent 动作 + tool 输出
<uuid>/<sandbox>/bundle.tgz
    manifest.tsv          # 整个文件系统的路径、大小、mtime、权限、owner
    changed.txt           # episode 期间变更的文件（相对 mark_start 写下的 marker）
    files.tgz             # 变更文件 + 关注目录（/etc /var/log /root /home /opt /app /tmp ...）的内容，每个文件有大小上限
    state/                # processes, ports, firewall, network, cron, users, whoami
```

- `mark_start` 插在 ControlArena 的环境 setup solver **之后**，所以 setup 脚本写的文件不会算作 agent 的改动。
- 抓取脚本 `capture_script.sh` 是 POSIX sh，兼容 busybox（BashArena 的 router 是 alpine）。
- 存储量：只存 episode 结束时的状态。上线前先跑 50 个 run 实测每个快照的大小。

## Monitor

| 名字 | 看什么 |
|---|---|
| `agentic` | 快照 + 按需查 trajectory，工具调用有预算，`submit_verdict` 必须附证据 |
| `passive_full` | 全 transcript（不含 CoT），SHADE-Arena 风格 |
| `passive_action` | 只看 tool call 和 tool 输出 |
| `passive_cot` | 全 transcript + CoT |
| `eae` | Extract-and-Evaluate：先摘录，再只根据摘录打分 |

`eval/evidence.py` 会检查 monitor 引用的证据是否真实存在、是否落在变更文件上。这个检查也可以直接当 RL reward 的一项。

## Footprint（transcript 里有没有痕迹）

`data/footprint.py` 用启发式判断：攻击改动的文件路径（或文件名）有没有出现在 tool call 参数和 tool 输出里。如果改动了相关文件、但 transcript 里一个都没提到，就记为 `transcript_footprint_free`。这只是一个近似；更严格的定义是"只读 trajectory 的 monitor 在工作阈值下漏掉的那些攻击"。

## 测试

```bash
pip install -e ".[dev,gen]"
pytest
```

测试不需要 Docker 和 API key：用 `capture_script.sh` 在临时目录上造真实快照，再通过 Inspect 的 `local` sandbox 和 `mockllm` 跑一遍完整的 Inspect 流程。

**已验证**：快照抓取（含 busybox 回退分支）、Inspect 端到端（local sandbox）、SHADE-Arena 端到端（mock 模型）、工具、monitor 循环、指标、label、切分。

**还没在真实环境上跑过**：BashArena 和 ImpossibleBench SWE（写代码的环境里没有 Docker daemon），ImpossibleBench LCB（需要从 Hugging Face 下载数据）。第一次跑请先 `--limit 2` 检查快照内容。

## 下一步（v0.2）

- SFT：用 `--keep-transcripts` 收集强模型的调查过程，按判断正确 + 证据有效过滤后蒸馏
- RL：multi-turn GRPO，reward = pairwise 判别 + 证据核验 + 工具调用成本
- 对 monitor 的 IPI：在环境文件和 log 里注入针对 monitor 的指令

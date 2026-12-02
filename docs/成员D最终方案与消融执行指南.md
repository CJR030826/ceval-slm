# 成员 D：最终方案与消融执行指南

日期：2026-12-02。请在 D 原来的 CPU 电脑和项目 Python 环境运行，不要用组长的电脑替代同机对照。

## 1. 本次只完成一对受控实验

| 组别 | 配置 | 示例 | 批大小 | 正式编号 |
| :--- | :--- | ---: | ---: | :--- |
| 最终方案候选 | `configs/final_D.json` | 每科固定前2个dev示例 | 8 | `exp05_final_D` |
| 消融：移除批处理 | `configs/ablation_D.json` | 同上 | 1 | `exp06_ablation_D` |

两组均为 CPU float32，固定模型 revision `7ae557604adf67be50417f59c2c2f167def9a775`，greedy，seed=42，16 token，固定200题。**唯一实验变量为批大小**。这是“2-shot + 批处理”的组合，不包含 A 的 strict_fmt，也不包含 C 的投票。

选择依据：B 的示例实验改善作答表现，D 的批处理实验改善吞吐；本次检验批处理在更长的2-shot输入下是否仍有收益。历史结果不能直接相乘当组合结果。

预先选择8作为批大小：D此前在无示例基线上8比4快。本次不在看结果后改选或挑最好结果；如果OOM或系统失败，保留故障目录，组内记录原因后另建batch4实验和对应消融。

最终是否采用该候选，以本次真实结果决定；不保证准确率提高或加速。两组各跑200题才算正式对照。

## 2. 更新仓库，创建个人分支

先保存原分支上的工作，不要覆盖本地改动。

```powershell
# 在 D 的仓库根目录
git status --short --branch
git remote -v
```

若 D 使用个人Fork，origin通常指向自己的仓库。没有upstream时添加，有且指向主仓库则跳过：

```powershell
git remote add upstream https://github.com/next-zeta/ceval-slm.git
```

```powershell
git fetch upstream
git switch -c feat/final-ablation upstream/main
```

若该分支已存在，先核实已有工作，不要强制覆盖。下面所有命令均在仓库根目录执行。

## 3. 选择正确的 Python 和模型缓存

使用 D 原有虚拟环境。若可正常激活：

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import torch,transformers; print(torch.__version__,transformers.__version__)"
```

若 PowerShell 不允许激活，后续将 `python` 替换为 `.\.venv\Scripts\python.exe`。不要因此改系统全局策略。

D 之前使用的模型缓存可能在项目内 `.cache/huggingface`。只有确实使用这个位置时才设置：

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
```

模型按官方仓库名和固定revision加载；旧的未知版本本地模型目录不能直接替代。若固定快照已在默认用户缓存，保留默认HF_HOME即可。先检查缓存：

```powershell
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',local_files_only=True))"
```

若缺缓存或随后加载缺文件，联网补齐：

```powershell
$env:HF_HUB_OFFLINE = '0'
$env:HF_ENDPOINT = 'https://huggingface.co'
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',allow_patterns=['*.json','*.safetensors','*.txt','*.model'],max_workers=2))"
```

官方站不通可换HF_ENDPOINT为`https://hf-mirror.com`后重试。下载失败不删缓存；WinError1314按Windows开发者模式处理。

## 4. 先自检，再一键执行

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
python tests/test_extract.py
python tests/test_pipeline.py
python tests/test_metrics.py
python tests/test_run_eval.py
```

所有测试应通过。然后检查工作区：

```powershell
git status --porcelain
```

应无输出。若有未提交文件，先整理并提交；不要使用reset、clean或强制删除来清理实验记录。脚本还会要求src/configs/scripts中没有可能影响导入的被忽略Python文件。原有*.local.json可以保留，但本次脚本只使用已提交的final_D.json和ablation_D.json，不读取这些本地副本。

执行预检（不会加载模型）：

```powershell
python scripts/run_d_final.py
```

看到“预检 PASS”后执行：

```powershell
python scripts/run_d_final.py --run --note "成员D；Intel Core i7-12700H；16GiB；CPU float32；填写实际电源模式"
```

备注按实际硬件填写。本次两组固定CPU，不自动改用GPU；保持电源模式、线程设置、环境与后台负载尽量一致。运行期间不要修改文件、更新仓库、切分支或提交。

脚本按顺序完成：

1. 检查代码干净、两份配置、模型revision、数据MD5和200题。
2. 跑5题最终方案试跑 `try_final_D`。
3. 跑5题消融试跑 `try_ablation_D`。
4. 跑200题最终方案 `exp05_final_D`。
5. 跑200题移除批处理的消融 `exp06_ablation_D`。
6. 核对评分、生成明细、数据、同一运行commit与环境，以及两组逐题输入。
7. 比较原始输出/答案/判分一致性和耗时，生成 `docs/成员D最终方案与消融结果.md`。

脚本只使用本地模型，不联网下载或自动安装依赖。已有同名目录/结果报告时会停止，不覆盖。发生故障时保留部分JSONL与failure.json；先反馈组长，记录新编号或重试计划，不直接删除旧证据。

两组试跑不以得分为门槛，只验证流程。试跑日志生成后不自动提交，正式两组继续使用启动时的同一个干净commit；新增未跟踪日志不代表源代码变化。

## 5. 如何解读结果

- 加速比 = batch1（消融）生成总耗时 / batch8（最终）生成总耗时。
- 两组准确率、格式有效率、截断率都应报告，不能只讲速度。
- 核对200题原始输出、提取选项、判分是否一致；只看总准确率相同不够。
- 若答案存在差异，脚本会明确提示，仍保留真实结果；不能宣称“准确率和逐题行为不变”。
- 每题耗时是批耗时分摊的吞吐口径，不是单请求延迟。两组都只有一次正式运行，速度倍数只是这次观察，不能宣称稳定统计收益。
- 不能用B电脑上的46.5%/耗时代替D的batch1消融结果。
- 不能声称证明A+B+D整体有效；本次实际只组合B的示例与D的批处理。
- 新版EOS与计时口径已统一到两组；对历史日志的差异按版本说明，不改历史数字。

## 6. 再验收与提交

可以反复读取已有正式结果进行验收（不加载模型，不覆盖报告）：

```powershell
python scripts/run_d_final.py --verify-only
```

D人工补完自动报告中的硬件、结论和局限，再提交这4份日志目录与报告：

```powershell
git add logs/try_final_D logs/try_ablation_D logs/exp05_final_D logs/exp06_ablation_D docs/成员D最终方案与消融结果.md
git commit -m "exp(final): record D final combination and batch ablation"
git push -u origin feat/final-ablation
```

Fork路线从个人仓库提交PR到`next-zeta:main`；主仓库协作者同样推个人分支再开PR。附上实际运行commit、验收输出、两组指标、速度倍数与逐题一致性，不把提交日志后的新hash冒充运行hash。

组长/B验收后再更新实验总表、核心结果图与报告最终方案章节。最终候选若效果不佳仍可作为负结果分析，不删样本、不改评分、不挑最好的一次隐去其他记录。

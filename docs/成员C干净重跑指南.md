# 成员 C：干净版本重跑基线与三次采样投票

更新时间：2026-12-01。将本指南交给 C，所有实验由 C 在原来的 RTX 3060 Laptop GPU 电脑上执行。

## 1. 本次要完成什么

旧投票实验 `exp03_voting` 的运行版本是 `25f0484-dirty`，本地配置未入库，无法完整证明运行时的代码和模型来源。新版公共推理框架还修正了 GPU 同步计时、EOS 统计和生成日志。

因此本次必须在**同一个干净提交、同一设备环境**上各跑一份完整的基线和投票：

| 项目 | 基线 | 投票 |
| :--- | :--- | :--- |
| 已提交配置 | `configs/base_C_rerun.json` | `configs/vote_C_rerun.json` |
| 正式实验编号 | `exp00_base_C_v2` | `exp03_voting_C_v2` |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct | 相同 |
| 模型 revision | `7ae557604adf67be50417f59c2c2f167def9a775` | 相同 |
| 设备 / 精度 | cuda / float32 | 相同 |
| 模板 / 数据 / seed | base / 固定200题 / 42 | 相同 |
| batch_size / max_new_tokens | 1 / 16 | 相同 |
| 解码策略 | greedy，1次生成 | temperature=0.7、top_p=0.9，3次采样并投票 |

旧实验和日志全部保留，不改旧 commit 字段、不覆盖旧文件。新结果可与旧结果不同，以实际运行记录为准，不以复现 21% 为目标。

## 2. 拉取代码并开分支

在 C 自己的仓库根目录执行（例如原目录 `H:\Files\C-Eval\ceval-slm`，按实际位置调整）。先保存并提交原分支上的工作，`git status` 不应显示未解决的合并或进行中的变基。

```powershell
git status --short --branch
git remote -v
```

C 若使用 Fork，origin 通常是自己的仓库。先检查 upstream；没有 upstream 时添加：

```powershell
git remote add upstream https://github.com/next-zeta/ceval-slm.git
```

若 upstream 已存在且指向该主仓库，跳过 add；指向其他地址时先核实。

```powershell
git fetch upstream
git switch -c feat/voting-rerun upstream/main
```

已经有该分支时不要强制覆盖，先确认旧工作状态再切换。基线和投票都在此分支运行，期间不要切分支、改配置或更新代码。

## 3. 使用原来的 CUDA 环境并自检

激活 C 原有环境；不要照搬 A 的 CPU wheel 重装 PyTorch。旧环境是 Python 3.10.22、torch 2.5.1+cu124、transformers 4.57.6；本次尽量沿用，变更则如实记录。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -c "import torch,transformers; print('torch',torch.__version__,'transformers',transformers.__version__); print('cuda',torch.cuda.is_available()); assert torch.cuda.is_available(), '当前环境没有可用CUDA'; print(torch.cuda.get_device_name(0))"
python tests/test_extract.py
python tests/test_pipeline.py
python tests/test_metrics.py
python tests/test_run_eval.py
```

一项失败就先修复，不要带故障跑正式实验。dry-run 不加载模型，不能代替 CUDA 检查。

```powershell
python src/run_eval.py --config configs/base_C_rerun.json --dry-run
python src/run_eval.py --config configs/vote_C_rerun.json --dry-run
Get-FileHash data/ceval_subset_200.json,data/ceval_fewshot_pool.json -Algorithm MD5
```

期望 MD5：评测集 `496fefb60ec2610b6ff15115320b823d`；示例池 `e7fec2189bf35cd50018ef8e824a85e0`。

## 4. 核实并准备指定模型快照

两份配置直接使用 HF 仓库名和固定 revision，不能继续用旧的未知版本本地目录替代。

先检查指定快照是否已在当前用户的 HF 缓存中：

```powershell
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',local_files_only=True))"
```

打印路径只证明缓存中存在对应快照目录，不保证每个必要文件都完整；随后5题试跑会验证实际加载。

若未缓存或加载缺文件，需要先下载。旧 `models/` 目录可能不能直接复用到 HF 缓存，不要假定它就是相同 revision。

```powershell
$env:HF_HUB_OFFLINE = '0'
$env:HF_ENDPOINT = 'https://huggingface.co'
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',allow_patterns=['*.json','*.safetensors','*.txt','*.model'],max_workers=2))"
```

官方站超时可换 HF_ENDPOINT 为 `https://hf-mirror.com` 后重试。WinError 1314 时开启 Windows 开发者模式后重试，不删除已下载缓存。下载完成再设离线：

```powershell
$env:HF_HUB_OFFLINE = '1'
```

## 5. 确认干净版本，跑两组试跑

```powershell
git status --porcelain
git rev-parse HEAD
```

**运行前 status 应无输出**。若有新增代码/配置，即使日志不会标 dirty，也要先审查提交。两份配置已提交在主仓库，无需复制成被忽略的 local 文件。不要修改 seed、设备精度或输出上限。

```powershell
python src/run_eval.py --config configs/base_C_rerun.json --limit 5 --exp_id try_base_C_v2 --note '成员C；RTX3060Laptop；cuda float32；新版框架试跑'
python src/run_eval.py --config configs/vote_C_rerun.json --limit 5 --exp_id try_voting_C_v2 --note '成员C；RTX3060Laptop；cuda float32；新版框架试跑'
```

日志只代表实际输出，不要求试跑准确率达到某个数值。已有同名日志就换一个新的编号，并保持正式配置与实验说明同步，禁止使用 overwrite 删除证据。

试跑会产生未跟踪日志，先提交试跑记录，使正式两组从同一完全干净的提交开始：

```powershell
git add logs/try_base_C_v2 logs/try_voting_C_v2
git commit -m "exp(voting): record C clean rerun smoke tests"
git status --porcelain
git rev-parse HEAD
```

记下这个完整 hash。下面两组正式运行应记录同一个 hash。

## 6. 正式重跑：基线与投票，中间不提交、不改代码

```powershell
python src/run_eval.py --config configs/base_C_rerun.json --note '成员C；RTX3060Laptop 6GB；cuda float32；新版框架干净基线'
python src/run_eval.py --config configs/vote_C_rerun.json --note '成员C；RTX3060Laptop 6GB；cuda float32；新版框架3次采样投票'
```

两组在同一窗口、同一环境运行；接通电源，保持性能模式和后台负载尽量一致。基线完成后新增的未跟踪日志不会改变当前 HEAD；暂时不编辑已跟踪文档，也不提交，等投票也完成后再统一整理。

两组都必须完成200题。系统异常时保留 failure.json 和部分 JSONL，解决后以新编号完整重跑；不要只重跑答错题。不要把旧版GPU计时的12分钟预估当作本次实际耗时。

## 7. 运行后验收

下面的检查不写文件、不修改旧日志，从每组 JSONL 重新核对评分、投票、数据身份与汇总。

```powershell
@'
import hashlib, json
from pathlib import Path
from src.metrics import build_summary
from src.extract import extract_answer
from src.run_eval import vote
revision = '7ae557604adf67be50417f59c2c2f167def9a775'
subset = Path('data/ceval_subset_200.json')
items = json.loads(subset.read_text(encoding='utf-8'))['items']
expected = sorted((i['subject'], i['qid'], i['answer']) for i in items)
summaries = []
for exp, count in [('exp00_base_C_v2', 1), ('exp03_voting_C_v2', 3)]:
    folder = Path('logs') / exp
    assert not (folder / 'failure.json').exists(), exp
    rows = [json.loads(x) for x in (folder / (exp + '.jsonl')).read_text(encoding='utf-8').splitlines()]
    s = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    assert len(rows) == 200
    assert sorted((r['subject'], r['qid'], r['gold']) for r in rows) == expected
    assert all(s[k] == v for k, v in build_summary(rows).items())
    assert s['subset_md5'] == hashlib.md5(subset.read_bytes()).hexdigest()
    assert s['generations_per_question'] == count
    assert s['total_n_calls'] == s['total_generate_api_calls'] == 200 * count
    assert s['model_revision'] == s['model_resolved_revision'] == revision
    assert s['env']['device'].startswith('cuda') and s['env']['dtype'] == 'float32'
    assert s['git_commit'] != 'unknown' and not s['git_commit'].endswith('-dirty')
    assert all(r['git_commit'] == s['git_commit'] for r in rows)
    for r in rows:
        gs = r['generations']
        assert len(gs) == count
        answers = [extract_answer(g['text_for_parsing'])[0] for g in gs]
        assert all('generated_token_ids' in g for g in gs)
        assert answers == [g['extracted'] for g in gs]
        final = answers[0] if count == 1 else vote(answers)
        assert final == r['extracted']
        assert r['correct'] == (final == r['gold'])
        assert r['format_valid'] == (final in ('A', 'B', 'C', 'D'))
    summaries.append(s)
    print(exp, s['git_commit'], s['accuracy'], s['format_valid_rate'], s['truncation_rate'], s['total_elapsed_s'])
a, b = summaries
assert a['git_commit'] == b['git_commit']
for key in ('model', 'model_revision', 'model_resolved_revision', 'generation_eos_token_id', 'template', 'template_sha1', 'fewshot_k', 'max_new_tokens', 'batch_size', 'seed', 'subset_md5', 'env'):
    assert a[key] == b[key], key
assert a['generations_per_question'] == 1 and not a['do_sample']
assert b['generations_per_question'] == 3 and b['do_sample']
assert b['temperature'] == 0.7 and b['top_p'] == 0.9
print('PASS: 200题两组、同干净commit、固定模型、CUDA FP32、生成明细和评分汇总均一致')
'@ | python -
```

若断言失败，停止提交正式结论，将报错及相关汇总给组长核查；不能删断言、改日志凑通过。若更换了实验编号，检查代码里两处编号也要对应替换。

## 8. 交付与提交 PR

创建并填写 `docs/成员C重跑记录.md`，至少包含：运行 hash、设备与版本、模型 revision、两组指标、各学科准确率、错变对/对变错、平票与无效票、时间与生成次数。新的模型/EOS/计时口径与历史日志分开说明。

结论表述为“采样 + 多次生成 + 投票整体策略”的变化，不能单独归因于投票。不要为提高分数改解析器或平票规则。原始 dirty 结果保持为历史记录，新结果若不同如实报告。

```powershell
git add logs/exp00_base_C_v2 logs/exp03_voting_C_v2 docs/成员C重跑记录.md
git commit -m "exp(voting): record C clean baseline and voting rerun"
git push -u origin feat/voting-rerun
```

上面 push 适用于 origin 指向 C 自己的 Fork；有主仓库写权限且 origin 指向主仓库时也可推个人分支。最后在 GitHub 创建 `feat/voting-rerun → next-zeta:main` 的 PR，附运行 hash、验收输出与结果说明。由组长审查后再更新总表中的正式引用。

B 的后续交叉复现应使用这次新运行的明确 commit 与两份配置，使用新的复现实验编号，不覆盖 C 的日志。

#!/usr/bin/env python3
"""Qwen2.5-1.5B 组内重跑入口。plan 不加载模型，smoke/run 离线推理。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_d_final import MD5S, git
from src.extract import extract_answer
from src.metrics import build_summary
from src.prompts import build_prompt, template_signature
from src.run_eval import load_pool, load_subset, shots_for, vote

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PARSER = "exact_option_text"
MODEL_FILES = ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json", "vocab.json")
WEIGHT_SIZE = 3087467144
REPRO_TARGET = {"A": "B", "B": "C", "C": "D", "D": "A"}
IMPROVEMENTS = {
    "A": {"template": "strict_fmt"},
    "B": {"template": "fewshot", "fewshot_k": 2},
    "C": {"n_samples": 3, "do_sample": True},
    "D": {"batch_size": 8},
}
DEFAULT_QUESTIONS = 400
DATASETS = {
    200: {
        "subset": "data/ceval_subset_200.json",
        "fewshot_pool": "data/ceval_fewshot_pool.json",
        "log_dir": "logs/1.5b",
        "smoke_log_dir": ".cache/qwen15b-smoke",
    },
    400: {
        "subset": "data/ceval_subset_400.json",
        "fewshot_pool": "data/ceval_fewshot_pool_400.json",
        "log_dir": "logs/1.5b-400",
        "smoke_log_dir": ".cache/qwen15b-smoke-400",
    },
}
MANIFEST_400 = "data/subset_manifest_400.json"


def plan(member, task, device=None, suffix=None, questions=DEFAULT_QUESTIONS):
    dataset = DATASETS[questions]
    if task == "final" and member != "D":
        raise ValueError("最终方案任务只分配给 D")
    target = REPRO_TARGET[member] if task == "repro" else member
    device = device or ("cuda" if target == "C" and task != "repro" else "cpu")
    cfg = {
        "owner": member, "model": MODEL, "model_revision": REVISION,
        "answer_parser": PARSER, "template": "base", "fewshot_k": 0,
        "n_samples": 1, "do_sample": False, "temperature": 0.7, "top_p": 0.9,
        "max_new_tokens": 16, "batch_size": 1, "seed": 42, "limit": None,
        "device": device, "dtype": "float16" if device == "cuda" else "float32",
        **{key: dataset[key] for key in ("subset", "fewshot_pool", "log_dir")},
    }
    if task == "final":
        reference = dict(cfg, template="fewshot", fewshot_k=2)
        jobs = [("final_ablation_batch1", reference), ("final_candidate_batch8", dict(reference, batch_size=8))]
    else:
        improvement = {"A": "prompt", "B": "fewshot", "C": "voting", "D": "batch8"}[target]
        prefix = f"repro_{target}_" if task == "repro" else ""
        jobs = [(prefix + "base", cfg), (prefix + improvement, dict(cfg, **IMPROVEMENTS[target]))]
    tail = f"_{member}" + (f"_{suffix}" if suffix else "")
    return [dict(settings, exp_id=f"qwen15b_{name}{tail}") for name, settings in jobs]


def check_dataset(questions=DEFAULT_QUESTIONS):
    dataset = DATASETS[questions]
    if questions == 200:
        hashes = MD5S
    else:
        manifest = json.loads((ROOT / MANIFEST_400).read_text(encoding="utf-8"))
        files = manifest.get("files") if isinstance(manifest, dict) else None
        hashes = {}
        for name in (dataset["subset"], dataset["fewshot_pool"]):
            basename = Path(name).name
            entry = files.get(basename) if isinstance(files, dict) else None
            expected = entry.get("md5") if isinstance(entry, dict) else None
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", expected):
                raise ValueError(f"{MANIFEST_400} 缺少有效的数据指纹：{basename}")
            hashes[name] = expected.lower()
    for name, expected in hashes.items():
        if hashlib.md5((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"数据指纹不符：{name}")
    items, _ = load_subset(ROOT / dataset["subset"], None)
    if len(items) != questions:
        raise ValueError(f"{dataset['subset']} 应有 {questions} 题，实际 {len(items)} 题")
    return hashes


def dataset_questions(cfg):
    for questions, dataset in DATASETS.items():
        if cfg["subset"] == dataset["subset"] and cfg["fewshot_pool"] == dataset["fewshot_pool"]:
            return questions
    raise ValueError("评测集与少样本池必须来自同一份冻结数据")


def run_limit(count, questions):
    if not 1 <= count <= questions:
        raise ValueError(f"运行题数必须在 1–{questions} 之间，实际为 {count}")
    return None if count == questions else count


def check_model_cache():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError as exc:
        raise ValueError("缺少 huggingface_hub，请先安装项目依赖") from exc
    for name in MODEL_FILES:
        cached = try_to_load_from_cache(MODEL, name, revision=REVISION)
        if not isinstance(cached, str) or not Path(cached).is_file():
            raise ValueError(f"固定模型快照缺少 {name}，请按指南下载后再试跑")
        size = Path(cached).stat().st_size
        if size == 0 or (name == "model.safetensors" and size != WEIGHT_SIZE):
            raise ValueError(f"固定模型快照的 {name} 大小异常，请检查缓存")


def prepare_model():
    try:
        check_model_cache()
    except ValueError:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ValueError("缺少 huggingface_hub，请先安装项目依赖") from exc

        snapshot_download(MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES), max_workers=2)
        check_model_cache()
    print(f"模型缓存已就绪：{MODEL} @ {REVISION}")


def verify_run(cfg, count):
    questions = dataset_questions(cfg)
    limit = run_limit(count, questions)
    hashes = check_dataset(questions)
    exp = cfg["exp_id"]
    directory = ROOT / cfg["log_dir"] / exp
    if (directory / "failure.json").exists():
        raise ValueError(f"{exp} 有失败记录，不是完整结果")
    s = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory / f"{exp}.jsonl").read_text(encoding="utf-8").splitlines()]
    items, _ = load_subset(ROOT / cfg["subset"], limit)
    if len(rows) != len(items) or len(rows) != count:
        raise ValueError(f"{exp} 记录题数与计划不一致")
    expected = {k: cfg[k] for k in ("exp_id", "owner", "model", "model_revision", "answer_parser", "template",
                "fewshot_k", "do_sample", "temperature", "top_p", "batch_size", "max_new_tokens", "seed")}
    expected.update(model_resolved_revision=REVISION, generations_per_question=cfg["n_samples"],
                    subset=Path(cfg["subset"]).name, subset_md5=hashes[cfg["subset"]], limit=limit,
                    template_sha1=template_signature(cfg["template"]))
    for key, value in expected.items():
        if key not in s or s[key] != value:
            raise ValueError(f"{exp} 的 {key} 与计划不符")
    if limit is None:
        recorded = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        if recorded != dict(cfg, limit=limit):
            raise ValueError(f"{exp} 的归档配置与计划不符")
    if s["env"]["device"].split(":")[0] != cfg["device"] or s["env"]["dtype"] != cfg["dtype"]:
        raise ValueError(f"{exp} 的实际设备或精度与计划不符")
    if not re.fullmatch(r"[0-9a-f]{7,64}", s["git_commit"]):
        raise ValueError(f"{exp} 未记录干净的运行提交")
    batch_size = cfg["batch_size"]
    expected_calls = ((count + batch_size - 1) // batch_size) * cfg["n_samples"]
    if s.get("total_generate_api_calls") != expected_calls:
        raise ValueError(f"{exp} 的实际调用数与批处理计划不一致")
    pool = load_pool(ROOT / cfg["fewshot_pool"])
    for index, (r, item) in enumerate(zip(rows, items)):
        batch_start = index // batch_size * batch_size
        if r["batch_index"] != index // batch_size + 1 or r["batch_size"] != min(batch_size, count - batch_start):
            raise ValueError(f"{exp} 的逐题批次记录与计划不符")
        prompt = build_prompt(item, cfg["template"], shots_for(pool, item["subject"], cfg["fewshot_k"]))
        if not r["prompt"].endswith(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"):
            raise ValueError(f"{exp} 的日志提示词与配置不符：{item['subject']}/{item['qid']}")
        identity = item["subject"], item["qid"], item["answer"]
        if (r["subject"], r["qid"], r["gold"]) != identity or r["git_commit"] != s["git_commit"]:
            raise ValueError(f"{exp} 题序、答案或提交不一致")
        gs = r["generations"]
        if len(gs) != cfg["n_samples"] or len(gs) != r["n_calls"]:
            raise ValueError(f"{exp} 生成次数不一致")
        parsed = [extract_answer(g["text_for_parsing"], options=item["options"]) for g in gs]
        answers = [a for a, _ in parsed]
        final = answers[0] if len(answers) == 1 else vote(answers)
        if (parsed != [(g["extracted"], g["rule"]) for g in gs]
                or r["extracted"] != final or r["correct"] != (final == r["gold"])
                or r["format_valid"] != (final is not None)):
            raise ValueError(f"{exp} 有无法复算的判分：{identity[:2]}")
    if any(s.get(k) != v for k, v in build_summary(rows).items()):
        raise ValueError(f"{exp} 的汇总无法由逐题日志复算")
    return s, rows


def verify_pair(jobs, count, commit=None):
    (a, ar), (b, br) = [verify_run(cfg, count) for cfg in jobs]
    for key in ("git_commit", "env", "generation_eos_token_id", "subset_md5"):
        if a[key] != b[key]:
            raise ValueError(f"两组 {key} 不一致，不能作为同机受控对照")
    if commit is not None and any(git("rev-parse", s["git_commit"]) != commit for s in (a, b)):
        raise ValueError("日志提交与启动提交不符")
    if jobs[0]["template"] == jobs[1]["template"] and any(x["prompt"] != y["prompt"] for x, y in zip(ar, br)):
        raise ValueError("模板相同的两组输入却不一致")
    for s in (a, b):
        print(f"{s['exp_id']}: {s['correct']}/{count} ({s['accuracy']:.1%})；"
              f"可解析 {s['format_valid_rate']:.1%}；截断 {s['truncation_rate']:.1%}；"
              f"生成耗时 {s['total_elapsed_s']:.3f}s")
    print(f"错变对 {sum(not x['correct'] and y['correct'] for x, y in zip(ar, br))}；"
          f"对变错 {sum(x['correct'] and not y['correct'] for x, y in zip(ar, br))}；"
          f"逐题提取一致 {sum(x['extracted'] == y['extracted'] for x, y in zip(ar, br))}/{count}")
    if b["total_elapsed_s"] > 0:
        print(f"生成耗时倍率（第一组 / 第二组）：{a['total_elapsed_s'] / b['total_elapsed_s']:.3f}")
    print(f"核验通过，运行提交 {a['git_commit']}；本脚本未提交或上传日志。")
    if run_limit(count, dataset_questions(jobs[0])) is None:
        print("请人工检查后执行：git add " + " ".join(f"{cfg['log_dir']}/{cfg['exp_id']}" for cfg in jobs))
    else:
        print("试跑日志仅留在 .cache；确认结果后使用相同参数执行 run。")


def execute(jobs, count, note):
    questions = dataset_questions(jobs[0])
    if any(dataset_questions(cfg) != questions for cfg in jobs[1:]):
        raise ValueError("两组实验必须使用相同的冻结数据")
    limit = run_limit(count, questions)
    check_dataset(questions)
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("开跑前工作区须干净。请先保存或提交自己的改动及已有日志。")
    for cfg in jobs:
        if (ROOT / cfg["log_dir"] / cfg["exp_id"]).exists():
            raise ValueError(f"已有日志，不覆盖：{cfg['exp_id']}。需要新一轮时用 --suffix。")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", "import torch, transformers; "
                             + ("assert torch.cuda.is_available(), 'CUDA unavailable'" if jobs[0]["device"] == "cuda" else "pass")],
                            cwd=ROOT, env=env, check=False)
    if result.returncode:
        raise ValueError("Python 依赖或 CUDA 检查失败。请先准备自己的环境。")
    check_model_cache()
    config_dir = ROOT / ".cache" / ("qwen15b-configs" if questions == 200 else f"qwen15b-configs-{questions}")
    config_dir.mkdir(parents=True, exist_ok=True)
    for cfg in jobs:
        if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("运行期间提交或受版本控制的文件发生变化")
        cfg = dict(cfg, limit=limit)
        path = config_dir / f"{cfg['exp_id']}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cmd = [sys.executable, "-X", "utf8", "src/run_eval.py", "--config", str(path), "--note", note]
        if limit is not None:
            # run_eval 使用 CLI 的 --limit 截取题目并记录到汇总。
            cmd += ["--limit", str(limit)]
        print(f"开始 {cfg['exp_id']}（{count} 题）", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        if limit is None:
            archive = ROOT / cfg["log_dir"] / cfg["exp_id"] / "run_config.json"
            with archive.open("x", encoding="utf-8", newline="\n") as file:
                json.dump(cfg, file, ensure_ascii=False, indent=2)
                file.write("\n")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("运行期间提交或受版本控制的文件发生变化")
    verify_pair(jobs, count, commit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "plan", "smoke", "run", "verify"))
    parser.add_argument("--member", choices=tuple(IMPROVEMENTS), help="除 prepare 外均需指定成员")
    parser.add_argument("--task", choices=("core", "final", "repro"), default="core")
    parser.add_argument("--questions", type=int, choices=tuple(DATASETS), default=DEFAULT_QUESTIONS,
                        help="冻结题集大小，默认 400；历史实验使用 200")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="CPU FP32 / CUDA FP16；同一对照统一")
    parser.add_argument("--suffix", help="新一轮编号，如 v2；不会覆盖旧日志")
    parser.add_argument("--note", default="", help="设备型号、内存或显存及运行备注")
    args = parser.parse_args()
    if args.stage != "prepare" and args.member is None:
        parser.error("请使用 --member 指定成员 A、B、C 或 D")
    if args.suffix and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", args.suffix):
        parser.error("--suffix 须为 1–32 个英文字母、数字、下划线或连字符，首位必须为字母或数字")
    try:
        if args.stage == "prepare":
            prepare_model()
            return
        jobs = plan(args.member, args.task, args.device, args.suffix, questions=args.questions)
        if args.stage == "plan":
            print(json.dumps(jobs, ensure_ascii=False, indent=2))
            return
        if args.stage == "verify":
            verify_pair(jobs, args.questions)
            return
        smoke = args.stage == "smoke"
        if smoke:
            smoke_log_dir = DATASETS[args.questions]["smoke_log_dir"]
            jobs = [dict(cfg, exp_id="try_" + cfg["exp_id"], log_dir=smoke_log_dir) for cfg in jobs]
        execute(jobs, 5 if smoke else args.questions, args.note)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"执行失败：{exc}。已有日志保留，请检查后再操作。\n")


if __name__ == "__main__":
    main()

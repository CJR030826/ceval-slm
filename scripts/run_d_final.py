#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""D 的最终组合与移除批处理的消融。默认只预检；--run 才加载模型运行。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.extract import extract_answer
from src.metrics import build_summary
from src.prompts import build_prompt
from src.run_eval import load_config, load_pool, load_subset, shots_for

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CONFIGS = ("configs/final_D.json", "configs/ablation_D.json")
MD5S = {
    "data/ceval_subset_200.json": "496fefb60ec2610b6ff15115320b823d",
    "data/ceval_fewshot_pool.json": "e7fec2189bf35cd50018ef8e824a85e0",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    exe = shutil.which("git")
    if not exe and Path(r"C:\Program Files\Git\cmd\git.exe").is_file():
        exe = r"C:\Program Files\Git\cmd\git.exe"
    require(exe, "找不到 git，请先安装并加入 PATH")
    result = subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", check=True)
    return result.stdout.strip()


def preflight():
    # 包含未跟踪文件：避免新增代码没提交、dirty 检测却漏报。
    require(not git("status", "--porcelain"), "工作区不干净：先整理并提交改动/日志，不要强制清理")
    ignored = git("ls-files", "--others", "--ignored", "--exclude-standard", "src", "configs", "scripts")
    ignored_inputs = [p for p in ignored.splitlines() if Path(p).suffix == ".py"]
    require(not ignored_inputs,
            "src/configs/scripts 中有被忽略的 Python 文件，可能影响导入；请先人工确认并移出这些目录")
    for name, expected in MD5S.items():
        require(hashlib.md5((ROOT / name).read_bytes()).hexdigest() == expected, "数据指纹不同: " + name)
    cfgs = [load_config(str(ROOT / name), {}) for name in CONFIGS]
    require({k for k in cfgs[0] if cfgs[0][k] != cfgs[1][k]} == {"exp_id", "batch_size", "_config_path"},
            "两份配置除实验编号与批大小外必须一致")
    for cfg, batch in zip(cfgs, (8, 1)):
        require(cfg["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and cfg["model_revision"] == REVISION,
                "模型名称或 revision 不符")
        require(cfg["template"] == "fewshot" and cfg["fewshot_k"] == 2, "必须固定 2-shot")
        require(cfg["device"] == "cpu" and cfg["dtype"] == "float32", "D 本轮固定 CPU float32")
        require(cfg["batch_size"] == batch and not cfg["do_sample"] and cfg["n_samples"] == 1,
                "批大小或解码策略不符")
        require(cfg["max_new_tokens"] == 16 and cfg["seed"] == 42 and cfg["limit"] is None,
                "token上限/种子/题数不符")
    items, _ = load_subset(ROOT / cfgs[0]["subset"], None)
    pool = load_pool(ROOT / cfgs[0]["fewshot_pool"])
    require(len(items) == 200, "需要200题")
    for item in items:
        shots = shots_for(pool, item["subject"], 2)
        require(all(s["source_split"] == "dev" for s in shots), "示例必须来自dev")
        require(build_prompt(item, "fewshot", shots) == build_prompt(item, cfgs[1]["template"], shots),
                "两组提示词不同")
    return cfgs, items, pool, git("rev-parse", "--short", "HEAD")


def load_result(exp, cfg, items, pool):
    folder = ROOT / "logs" / exp
    require(not (folder / "failure.json").exists(), exp + " 有故障记录，不可作为完整结果")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / (exp + ".jsonl")).read_text(encoding="utf-8").splitlines()]
    require(len(rows) == 200, exp + " 必须有200行")
    require([(r["subject"], r["qid"], r["gold"]) for r in rows] ==
            [(i["subject"], i["qid"], i["answer"]) for i in items], exp + " 题目身份/顺序/答案不同")
    calculated = build_summary(rows)
    require(all(summary.get(k) == v for k, v in calculated.items()), exp + " 汇总无法由逐题复算")
    for key in ("model", "model_revision", "template", "fewshot_k", "batch_size", "max_new_tokens", "seed", "do_sample"):
        require(summary[key] == cfg[key], exp + " 与配置不符: " + key)
    require(summary["n_samples"] == 200 and summary["generations_per_question"] == 1, "题数/生成次数异常")
    require(summary["total_n_calls"] == 200 and summary["total_generate_api_calls"] == math.ceil(200 / cfg["batch_size"]),
            exp + " 生成计数异常")
    require(summary["model_resolved_revision"] == REVISION, exp + " 实际模型版本不同")
    require(summary["env"]["device"] == "cpu" and summary["env"]["dtype"] == "float32", "设备/精度不同")
    require(summary["subset_md5"] == MD5S["data/ceval_subset_200.json"], "数据MD5不同")
    require(summary["git_commit"] != "unknown" and not summary["git_commit"].endswith("-dirty"), "需要干净commit")
    eos = summary["generation_eos_token_id"]
    eos = {eos} if isinstance(eos, int) else set(eos)
    for index, (row, item) in enumerate(zip(rows, items)):
        require(row["git_commit"] == summary["git_commit"], "逐题commit不同")
        require(row["batch_index"] == index // cfg["batch_size"] + 1, "批次编号异常")
        require(row["batch_size"] == min(cfg["batch_size"], 200 - index // cfg["batch_size"] * cfg["batch_size"]),
                "批内题数异常")
        user = build_prompt(item, "fewshot", shots_for(pool, item["subject"], 2))
        require(row["prompt"].endswith("<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"),
                "完整输入与固定2-shot不一致")
        require(len(row["generations"]) == 1, "每题应仅生成一次")
        gen = row["generations"][0]
        answer, rule = extract_answer(gen["text_for_parsing"])
        require(row["raw_output"] == gen["text_for_parsing"], "解析文本不一致")
        require((answer, rule) == (gen["extracted"], gen["rule"]) == (row["extracted"], row["rule"]), "解析不一致")
        require(row["correct"] == (answer == row["gold"]) and row["format_valid"] == (answer in ("A", "B", "C", "D")),
                "逐题评分不一致")
        ids = gen["generated_token_ids"]
        end = next((j for j, token in enumerate(ids) if token in eos), None)
        require(gen["output_tokens"] == row["output_tokens"] == len(ids[:end]), "token统计异常")
        require(gen["truncated"] == row["truncated"] == (end is None and len(ids) >= cfg["max_new_tokens"]), "截断统计异常")
    return summary, rows


def verify(cfgs, items, pool):
    results = [load_result(c["exp_id"], c, items, pool) for c in cfgs]
    (final, frows), (abl, arows) = results
    for key in ("git_commit", "env", "model_revision", "model_resolved_revision", "generation_eos_token_id", "subset_md5"):
        require(final[key] == abl[key], "两组必须一致: " + key)
    same_prompt = sum(a["prompt"] == b["prompt"] for a, b in zip(frows, arows))
    require(same_prompt == 200, "两组输入必须逐字一致")
    counts = {
        "same_raw_output": sum(a["raw_output"] == b["raw_output"] for a, b in zip(frows, arows)),
        "same_extracted": sum(a["extracted"] == b["extracted"] for a, b in zip(frows, arows)),
        "same_score": sum(a["correct"] == b["correct"] for a, b in zip(frows, arows)),
    }
    require(final["total_elapsed_s"] > 0 and abl["total_elapsed_s"] > 0, "耗时必须为正")
    speedup = abl["total_elapsed_s"] / final["total_elapsed_s"]
    print("日志完整性与控制变量验收 PASS")
    for s in (final, abl):
        print(s["exp_id"], "acc=", s["accuracy"], "format=", s["format_valid_rate"],
              "truncation=", s["truncation_rate"], "generate_s=", s["total_elapsed_s"])
    print("批处理相对移除批处理的速度倍数:", round(speedup, 3))
    print("逐题一致数量 / 200:", counts)
    if any(v != 200 for v in counts.values()):
        print("注意：批处理输出存在差异，必须披露，不能宣称逐题一致；这不是删题或改分的理由。")
    return results, counts, speedup


def report(results, counts, speedup):
    (final, _), (abl, _) = results
    path = ROOT / "docs" / "成员D最终方案与消融结果.md"
    require(not path.exists(), "结果报告已存在，不覆盖：" + str(path))
    text = "# 成员 D：最终方案与移除批处理的消融\n\n"
    text += "本报告由执行脚本从两组200题日志校验后生成，D需补充硬件、分析和局限。\n\n"
    text += "最终方案为2-shot + batch=8；消融为相同2-shot + batch=1，仅移除批处理。\n\n"
    text += "运行提交：`" + final["git_commit"] + "`；模型revision：`" + REVISION + "`。\n\n"
    text += "| 指标 | 最终方案 | 移除批处理 |\n| :--- | ---: | ---: |\n"
    for label, key in [("准确率", "accuracy"), ("格式有效率", "format_valid_rate"), ("截断率", "truncation_rate"),
                       ("生成总耗时(s)", "total_elapsed_s"), ("平均输出token/题", "avg_output_tokens"),
                       ("generate调用数", "total_generate_api_calls")]:
        text += f"| {label} | {final[key]} | {abl[key]} |\n"
    text += f"\n速度倍数（消融耗时 / 最终方案耗时）：{speedup:.3f}。单次运行观察，不能宣称稳定加速。\n\n"
    text += "逐题一致数量 / 200：`" + json.dumps(counts) + "`。\n\n"
    text += "## D 需补充\n\n- 实际设备、内存、电源与线程设置。\n- 是否加速、准确率和逐题输出有无变化及解释。\n- 与历史各人实验的版本、设备和EOS统计差异；不跨设备比较耗时。\n- 若整体不满足预期，如实披露，不挑选结果。\n"
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("已生成", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="预检后运行两组5题与两组200题，再验收生成报告")
    parser.add_argument("--verify-only", action="store_true", help="仅读取已有正式日志并验收，不加载模型或写报告")
    parser.add_argument("--note", default="成员D；CPU float32；最终方案与批处理消融", help="实际硬件备注")
    args = parser.parse_args()
    require(not (args.run and args.verify_only), "--run与--verify-only不可同时使用")
    os.chdir(ROOT)
    if args.verify_only:
        cfgs = [load_config(str(ROOT / name), {}) for name in CONFIGS]
        items, _ = load_subset(ROOT / cfgs[0]["subset"], None)
        pool = load_pool(ROOT / cfgs[0]["fewshot_pool"])
        verify(cfgs, items, pool)
        return
    cfgs, items, pool, commit = preflight()
    print("预检 PASS；运行版本", commit, "；最终2-shot batch8，对照2-shot batch1")
    if not args.run:
        print("尚未运行模型。确认环境与缓存后加 --run 执行。")
        return
    require(not (ROOT / "docs/成员D最终方案与消融结果.md").exists(), "结果报告已存在，请先审查，不覆盖")
    # 所有目标目录一起预检，避免跑完一组才发现第二组已有同名日志。
    jobs = [(CONFIGS[0], "try_final_D", 5), (CONFIGS[1], "try_ablation_D", 5),
            (CONFIGS[0], cfgs[0]["exp_id"], None), (CONFIGS[1], cfgs[1]["exp_id"], None)]
    for _, exp, _ in jobs:
        require(not (ROOT / "logs" / exp).exists(), "已有实验目录，不覆盖: " + exp)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
    for config, exp, limit in jobs:
        # 新日志未跟踪属预期；已跟踪内容和HEAD必须保持不变。
        require(git("rev-parse", "--short", "HEAD") == commit, "运行期间HEAD发生变化")
        require(not git("status", "--porcelain", "--untracked-files=no"), "运行期间已跟踪文件发生修改")
        cmd = [sys.executable, "-X", "utf8", "src/run_eval.py", "--config", config,
               "--exp_id", exp, "--note", args.note]
        if limit:
            cmd += ["--limit", str(limit)]
        print("运行：", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    require(git("rev-parse", "--short", "HEAD") == commit and
            not git("status", "--porcelain", "--untracked-files=no"), "完成时版本或文件已改变")
    results, counts, speedup = verify(cfgs, items, pool)
    require(all(s["git_commit"] == commit for s, _ in results), "日志版本不等于启动版本")
    report(results, counts, speedup)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print("停止：", exc, file=sys.stderr)
        sys.exit(1)

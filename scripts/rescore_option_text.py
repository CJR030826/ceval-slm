#!/usr/bin/env python
"""用完整选项匹配复评已有 JSONL，并输出原评分与补充评分。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.extract import RULE_OPTION_TEXT, extract_answer, format_valid
from src.metrics import build_summary
from src.run_eval import load_subset, vote


def score_log(path, items, subset_md5):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(items):
        raise ValueError(f"{path} 的题数与完整评测集不同")
    summary_path = path.with_name("summary.json")
    source = json.loads(summary_path.read_text(encoding="utf-8"))
    if source.get("subset_md5") != subset_md5 or source.get("n_samples") != len(items):
        raise ValueError(f"{path} 的摘要与指定评测集不一致")
    if source.get("answer_parser", "legacy") != "legacy":
        raise ValueError(f"{path} 已使用其他评分规则，请传入原始评分日志")

    rescored = []
    changes = []
    for row, item in zip(rows, items):
        if (row["subject"], row["qid"], row["gold"]) != (item["subject"], item["qid"], item["answer"]):
            raise ValueError(f"{path} 的题序或参考答案不匹配")
        generations = row.get("generations")
        texts = ([g["text_for_parsing"] for g in generations] if generations is not None
                 else row["raw_output"].split("\n===SAMPLE===\n"))
        if not texts or len(texts) != row["n_calls"]:
            raise ValueError(f"{path} 的生成次数不匹配")
        original = [extract_answer(text) for text in texts]
        original_answers = [answer for answer, _ in original]
        original_final = original_answers[0] if len(texts) == 1 else vote(original_answers)
        if (original_final != row["extracted"] or row["correct"] != (original_final == row["gold"])
                or row["format_valid"] != format_valid(original_final)):
            raise ValueError(f"{path} 无法复算原评分（{row['subject']} #{row['qid']}）")

        parsed = [extract_answer(text, options=item["options"]) for text in texts]
        answers = [answer for answer, _ in parsed]
        final = answers[0] if len(texts) == 1 else vote(answers)
        correct = final == row["gold"]
        rescored.append(dict(row, extracted=final, correct=correct, format_valid=format_valid(final)))
        if parsed != original:
            changes.append({
                "subject": row["subject"], "qid": row["qid"], "gold": row["gold"],
                "original_answer": original_final, "rescored_answer": final,
                "original_correct": row["correct"], "rescored_correct": correct,
                "option_text_matches": sum(rule == RULE_OPTION_TEXT for _, rule in parsed),
                "original_samples": original_answers, "rescored_samples": answers,
            })

    original_summary = build_summary(rows)
    if any(source.get(key) != value for key, value in original_summary.items()):
        raise ValueError(f"{summary_path} 与原始逐题日志不一致")
    return {
        "exp_id": source["exp_id"], "model": source["model"],
        "inference_commit": source["git_commit"], "log": str(path),
        "source_log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original": original_summary, "rescored": build_summary(rescored),
        "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="完整实验的逐题 JSONL 路径")
    parser.add_argument("--output", type=Path, required=True, help="新建复评 JSON 报告")
    parser.add_argument("--subset", type=Path, default=ROOT / "data/ceval_subset_200.json")
    args = parser.parse_args()
    items, _ = load_subset(args.subset, None)
    subset_md5 = hashlib.md5(args.subset.read_bytes()).hexdigest()
    try:
        report = {
            "answer_parser": "exact_option_text",
            "subset_md5": subset_md5,
            "experiments": [score_log(path.resolve(), items, subset_md5) for path in args.logs],
        }
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"[复评失败] {exc}\n")
    for result in report["experiments"]:
        before, after = result["original"], result["rescored"]
        print(f"{result['exp_id']}  {before['accuracy']:.1%} -> {after['accuracy']:.1%}  "
              f"({before['correct']} -> {after['correct']} / {after['n_samples']})")


if __name__ == "__main__":
    main()

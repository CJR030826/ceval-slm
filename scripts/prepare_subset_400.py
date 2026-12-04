#!/usr/bin/env python3
"""从固定 C-Eval 快照扩展本组题库，生成 400 题评测集和配套示例池。"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prepare_data import DATASET_NAME, FEWSHOT_PER_SUBJECT, SEED, _norm_row, sample_subset

REVISION = "617524a00b307ff6f9933702f724131fe12ca7ce"
BASE_FILES = {
    "ceval_subset_200.json": "496fefb60ec2610b6ff15115320b823d",
    "ceval_fewshot_pool.json": "e7fec2189bf35cd50018ef8e824a85e0",
}
# 根据学科覆盖和上游 val 题量设定配额，选题过程不读取模型日志。
QUOTAS = {
    "art_studies": 24,
    "chinese_language_and_literature": 22,
    "education_science": 24,
    "high_school_history": 20,
    "law": 22,
    "legal_professional": 22,
    "mao_zedong_thought": 22,
    "middle_school_history": 22,
    "modern_chinese_history": 22,
}


def load_source(subject):
    import pyarrow.parquet as pq

    result = {}
    for split in ("val", "dev"):
        url = (f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/{REVISION}/"
               f"{subject}/{split}-00000-of-00001.parquet")
        with urlopen(url, timeout=45) as response:
            raw_rows = pq.read_table(io.BytesIO(response.read())).to_pylist()
        rows = [_norm_row(row, subject, split) for row in raw_rows]
        result[split] = {row["qid"]: row for row in rows}
        if len(result[split]) != len(rows):
            raise ValueError(f"{subject}/{split} 的上游题号重复")
    return result


def read_base():
    items = []
    for name, expected in BASE_FILES.items():
        content = (ROOT / "data" / name).read_bytes()
        if hashlib.md5(content).hexdigest() != expected:
            raise ValueError(f"原始文件指纹不符：{name}")
        items.append(json.loads(content)["items"])
    return items


def _stem(row):
    return " ".join(unicodedata.normalize("NFC", row["question"]).split())


def _json_bytes(payload):
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def build():
    subset, pool = read_base()
    expected_val = dict(Counter(row["subject"] for row in subset))
    if set(expected_val) & QUOTAS.keys():
        raise ValueError("新增学科与原始学科重复")
    expected_val.update(QUOTAS)
    counts = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        for number, (subject, source) in enumerate(zip(QUOTAS, executor.map(load_source, QUOTAS)), 1):
            sampled, examples, stats = sample_subset(
                lambda _: source, (subject,), QUOTAS[subject], SEED, FEWSHOT_PER_SUBJECT
            )
            subset.extend(sampled)
            pool.extend(examples)
            counts.update(stats)
            print(f"[{number}/{len(QUOTAS)}] {subject}: {QUOTAS[subject]} 题", flush=True)
    for rows, split, expected in (
        (subset, "val", expected_val),
        (pool, "dev", dict.fromkeys(expected_val, FEWSHOT_PER_SUBJECT)),
    ):
        if Counter(row["subject"] for row in rows) != expected:
            raise ValueError(f"{split} 学科配额不符")
        if len({(r["subject"], r["qid"]) for r in rows}) != len(rows):
            raise ValueError(f"{split} 题号重复")
        if any(row["source_split"] != split for row in rows):
            raise ValueError(f"{split} 来源划分不符")
        rows.sort(key=lambda row: (row["subject"], row["qid"]))
    if len(subset) != 400 or len(pool) != 42:
        raise ValueError("预期 400 道评测题和 42 道示例题")
    overlap = {_stem(row) for row in subset} & {_stem(row) for row in pool}
    if overlap:
        raise ValueError(f"发现 {len(overlap)} 个 val/dev 重复题干，请先检查来源")

    by_question = defaultdict(list)
    for row in subset:
        key = (_stem(row), tuple(row["options"][letter] for letter in "ABCD"))
        by_question[key].append({k: row[k] for k in ("subject", "qid", "answer")})
    common = {"dataset": DATASET_NAME, "seed": SEED, "extension_revision": REVISION}
    payloads = {
        "ceval_subset_400.json": dict(meta=dict(common, split="val", subject_counts=expected_val), items=subset),
        "ceval_fewshot_pool_400.json": dict(meta=dict(common, split="dev", fewshot_per_subject=FEWSHOT_PER_SUBJECT), items=pool),
    }
    output = {name: _json_bytes(payload) for name, payload in payloads.items()}
    manifest = dict(common, base_files_md5=BASE_FILES, added_subjects=counts,
                    subject_counts=expected_val,
                    selection="Preserve all frozen rows. For each new subject independently sample sorted val IDs with random.Random(42), and take the first three sorted dev IDs.",
                    duplicate_option_groups=[rows for rows in by_question.values() if len(rows) > 1],
                    files={name: dict(md5=hashlib.md5(data).hexdigest(), sha256=hashlib.sha256(data).hexdigest(),
                                      bytes=len(data), n_items=len(payloads[name]["items"]))
                           for name, data in output.items()})
    output["subset_manifest_400.json"] = _json_bytes(manifest)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    output = build()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 检查所有现有产物后再创建缺失文件，便于复算和中断恢复。
    for name, content in output.items():
        path = args.output_dir / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"生成结果与现有文件不同：{path}")
    for name, content in output.items():
        path = args.output_dir / name
        if not path.exists():
            with path.open("xb") as file:
                file.write(content)
        print(f"{name}: {len(content)} bytes, MD5 {hashlib.md5(content).hexdigest()}")


if __name__ == "__main__":
    main()

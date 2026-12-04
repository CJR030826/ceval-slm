#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""extract.py 回归测试（不依赖 pytest）：

    python tests/test_extract.py

覆盖：显式标注、独占一行、中文表述、多候选取最后一次、全角字母、必须判 None 的边界。
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from extract import extract_answer, format_valid  # noqa: E402

CASES = [
    # (模型原始输出, 期望抽取结果, 期望规则)
    ("答案：B", "B", "answer_tag"),
    ("答案: C。", "C", "answer_tag"),
    ("答案是D", "D", "answer_tag"),
    ("最终答案：A", "A", "answer_tag"),
    ("B", "B", "standalone_letter"),
    ("B。", "B", "standalone_letter"),
    ("D\n", "D", "standalone_letter"),
    ("我认为答案是D", "D", "answer_tag"),
    ("A 不对，B 也不对。\n答案：C", "C", "answer_tag"),
    ("答案：A\n\n解析：……\n答案：D", "D", "answer_tag"),
    ("答案：Ｂ", "B", "answer_tag"),
    ("应选A", "A", "choose_verb"),
    ("我认为选 B 更合理", "B", "choose_verb"),
    # 以下必须判为格式无效（不猜）
    ("我不知道", None, "none"),
    ("", None, "none"),
    ("B. 因为该选项符合题意", None, "none"),
    ("选项 A、B、C、D 中有一个是对的", None, "none"),
]


OPTION_CASES = [
    ("D. 44", "D", "option_text"),
    ("\nＤ．44。\n解释：计算得到结果。", "D", "option_text"),
    ("B. 人民法院", "B", "option_text"),
    ("C. 44", None, "none"),  # 字母和选项正文不匹配
    ("D. 4", None, "none"),  # 截断的选项正文不作匹配
    ("D. 44，因为计算结果如此", None, "none"),
    ("分析如下：\nD. 44", None, "none"),
    ("D. 44\nB. 人民法院", None, "none"),
    ("D. 44\nB. （另一条未写完）", None, "none"),
    ("D. 44\n答案：B", "B", "answer_tag"),
]


def main() -> int:
    failed = 0
    for text, expect, expect_rule in CASES:
        got, rule = extract_answer(text)
        if got != expect or rule != expect_rule:
            failed += 1
            print("[FAIL] {!r}: got ({!r}, {!r}) expect ({!r}, {!r})".format(
                text, got, rule, expect, expect_rule))
    if format_valid("A") is not True or format_valid(None) is not False:
        failed += 1
        print("[FAIL] format_valid 判定异常")

    options = {"A": "甲", "B": "人民法院", "C": "丙", "D": "44"}
    for text, expect, expect_rule in OPTION_CASES:
        actual = extract_answer(text, options=options)
        if actual != (expect, expect_rule):
            failed += 1
            print(f"[FAIL] {text!r}: got {actual!r}, expected {(expect, expect_rule)!r}")

    total = len(CASES) + len(OPTION_CASES) + 1
    if failed:
        print("{} / {} 个用例失败".format(failed, total))
        return 1
    print("全部 {} 个用例通过".format(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())

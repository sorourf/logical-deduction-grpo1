"""
Answer extractor + multiple-choice correctness scorer for BIG-bench.

"""

from __future__ import annotations  

import re


ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
PAREN_RE      = re.compile(r"\(\s*([A-Ga-g])\s*\)")             
WORD_RE       = re.compile(r"(?<![A-Za-z])([A-Ga-g])(?![A-Za-z])")  


def extract_answer_text(response: str) -> str:
    m = ANSWER_TAG_RE.search(response)
    return m.group(1).strip() if m else ""


def normalize_letter(text: str) -> str | None:
 
    # Tier 1: prefer a parenthesized letter like "(B)".
    matches = PAREN_RE.findall(text)
    if matches:
        distinct = {m.upper() for m in matches}
        return distinct.pop() if len(distinct) == 1 else None

    # Tier 2: fall back to a standalone letter (not embedded in a word).
    matches = WORD_RE.findall(text)
    distinct = {m.upper() for m in matches}
    return distinct.pop() if len(distinct) == 1 else None


def score_letter_answer(response: str, gold_letter: str) -> float:

    inner = extract_answer_text(response)
    pred  = normalize_letter(inner)

    gold = normalize_letter(gold_letter)
    return 1.0 if (pred is not None and pred == gold) else 0.0



TEST_CASES = [
    # (model_response, gold_letter, expected_score)
    ("<answer>(B)</answer>",                                "(B)", 1.0),
    ("<answer>B</answer>",                                  "(B)", 1.0),
    ("<answer>b</answer>",                                  "(B)", 1.0),
    ("<answer>(B) The owl is the rightmost.</answer>",      "(B)", 1.0),
    ("<answer>(C)</answer>",                                "(B)", 0.0),
    ("<answer>B or C</answer>",                             "(B)", 0.0),
    ("<answer></answer>",                                   "(B)", 0.0),
    ("no answer tags at all",                               "(B)", 0.0),
    ("<think>I think (B)</think><answer>(B)</answer>",      "(B)", 1.0),
]


def main():
    passed = 0
    for i, (resp, gold, expected) in enumerate(TEST_CASES):
        got = score_letter_answer(resp, gold)
        ok = "PASS" if got == expected else "FAIL"
        if ok == "PASS":
            passed += 1
        print(f"[{ok}] case {i}: gold={gold} expected={expected} got={got}  | resp={resp!r}")
    print(f"\n{passed}/{len(TEST_CASES)} passed")


if __name__ == "__main__":
    main()

"""Benchmark rows -> the texts that must stay out of training (doc 008).

Pure functions over dataset rows, so the extraction is testable without
network access. A multiple-choice item is contaminated if its question and
the scored answer appear together, so both the separate fields and the
question+answer pairs are returned.
"""
from __future__ import annotations


def hellaswag_texts(row: dict) -> list[str]:
    """The context followed by each candidate ending."""
    ctx = row.get("ctx") or ""
    return [f"{ctx} {e}" for e in (row.get("endings") or []) if e]


def piqa_texts(row: dict) -> list[str]:
    goal = row.get("goal") or ""
    return [f"{goal} {s}" for s in (row.get("sol1"), row.get("sol2")) if s]


def _choices(row: dict) -> tuple[list[str], list]:
    choices = row.get("choices") or {}
    if isinstance(choices, dict):
        return [str(t) for t in (choices.get("text") or [])], list(choices.get("label") or [])
    return [str(t) for t in choices], []


def arc_texts(row: dict) -> list[str]:
    """Question, every choice, and the question followed by the correct one."""
    question = row.get("question") or ""
    texts, labels = _choices(row)
    out = [question, *texts]
    key = row.get("answerKey")
    if key in labels:
        out.append(f"{question} {texts[labels.index(key)]}")
    return [t for t in out if t]


def sciq_texts(row: dict) -> list[str]:
    question = row.get("question") or ""
    answer = row.get("correct_answer") or ""
    out = [question, answer, f"{question} {answer}", row.get("support") or ""]
    out += [row.get(f"distractor{i}") for i in (1, 2, 3)]
    return [t for t in out if t]


def blimp_texts(row: dict) -> list[str]:
    return [t for t in (row.get("sentence_good"), row.get("sentence_bad")) if t]

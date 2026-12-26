import pytest

from vibe.evalsets import arc_texts, blimp_texts, hellaswag_texts, piqa_texts, sciq_texts


def test_hellaswag_pairs_the_context_with_each_ending():
    row = {"ctx": "A man is riding a bike.", "endings": ["He falls off.", "He wins the race."]}
    assert hellaswag_texts(row) == [
        "A man is riding a bike. He falls off.",
        "A man is riding a bike. He wins the race.",
    ]
    assert hellaswag_texts({"ctx": "Only a context."}) == []


def test_piqa_pairs_the_goal_with_each_solution():
    assert piqa_texts({"goal": "How to open a jar?", "sol1": "Twist the lid.", "sol2": "Hit it."}) == [
        "How to open a jar? Twist the lid.",
        "How to open a jar? Hit it.",
    ]


def test_arc_includes_question_choices_and_the_correct_pair():
    row = {"question": "Which is a plant?",
           "choices": {"text": ["dog", "fern", "rock"], "label": ["A", "B", "C"]},
           "answerKey": "B"}
    assert arc_texts(row) == ["Which is a plant?", "dog", "fern", "rock",
                              "Which is a plant? fern"]
    numeric = {"question": "Q?", "choices": {"text": ["a", "b"], "label": [1, 2]}, "answerKey": 2}
    assert arc_texts(numeric)[-1] == "Q? b"
    assert arc_texts({"question": "Q?"}) == ["Q?"]
    assert arc_texts({"question": "Q?", "choices": {"text": ["a"], "label": []},
                      "answerKey": "Z"}) == ["Q?", "a"]


def test_sciq_includes_support_and_the_answered_question():
    row = {"question": "What is H2O?", "correct_answer": "water", "distractor1": "salt",
           "distractor2": "sand", "distractor3": "air", "support": "Water is a compound."}
    assert sciq_texts(row) == ["What is H2O?", "water", "What is H2O? water",
                               "Water is a compound.", "salt", "sand", "air"]


def test_blimp_returns_both_sentences():
    assert blimp_texts({"sentence_good": "Cats sleep.", "sentence_bad": "Cats sleeps."}) == \
        ["Cats sleep.", "Cats sleeps."]
    assert blimp_texts({"sentence_good": "Cats sleep."}) == ["Cats sleep."]

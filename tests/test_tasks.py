"""Task tests: conversation building on hand-made rows. No network: Hub loading is never exercised here."""

import os
import random

import pytest

from ashlm.chat import render
from ashlm.tasks import Identity, Mixture, SimpleSpelling, SpellingBee, Task
from ashlm.tasks.arc import arc_conversation, normalize_label
from ashlm.tasks.gsm8k import GSM8K, extract_answer, gsm8k_conversation, parse_solution
from ashlm.tasks.identity import INTENTS
from ashlm.tasks.mmlu import mmlu_conversation
from ashlm.tasks.smoltalk import valid_roles
from ashlm.tasks.spelling import filter_words, is_test_word

WORDS = ["strawberry", "apple", "banana", "mississippi", "cat", "dog", "zebra", "hello", "world", "python",
         "letter", "bookkeeper", "cherry", "grape", "orange", "lemon", "mango", "kiwi", "papaya", "melon",
         "Capital", "it", "toolongwordforus", "café"] + [f"word{i}" for i in range(3)]

GSM_ROW = {
    "question": "Weng earns $12 an hour. She did 50 minutes of babysitting. How much did she earn?",
    "answer": "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned "
              "0.2 x 50 = $<<0.2*50=10>>10.\n#### 10",
}


class ListTask(Task):
    """A tiny in-memory task, for testing slicing and Mixture."""

    def __init__(self, name, n, start=0, stop=None):
        super().__init__(start, stop)
        self.name, self.n = name, n

    def _size(self):
        return self.n

    def _example(self, i):
        return {"messages": [{"role": "user", "content": f"{self.name}{i}"}, {"role": "assistant", "content": "ok"}],
                "id": (self.name, i)}


# ----- base -----

def test_slicing():
    t = ListTask("a", 10, start=3, stop=7)
    assert len(t) == 4 and t.get(0)["id"] == ("a", 3) and t[3]["id"] == ("a", 6)
    with pytest.raises(IndexError):
        t.get(4)
    assert len(ListTask("a", 5, start=2, stop=100)) == 3  # stop past the end is clamped


def test_mixture_is_deterministic_and_covers_everything():
    a, b = ListTask("a", 30), ListTask("b", 5)
    m1, m2 = Mixture([a, b], seed=1), Mixture([a, b], seed=1)
    ids = [m1.get(i)["id"] for i in range(len(m1))]
    assert len(m1) == 35 and ids == [m2.get(i)["id"] for i in range(35)]
    assert sorted(ids) == sorted([("a", i) for i in range(30)] + [("b", i) for i in range(5)])
    assert ids != [m1.tasks[0].get(i)["id"] for i in range(30)] + [("b", i) for i in range(5)]  # actually shuffled
    assert [Mixture([a, b], seed=2).get(i)["id"] for i in range(35)] != ids  # the seed matters
    assert m1.kind == "chat"


def test_mixture_repeats_a_task_listed_twice():
    a, b = ListTask("a", 4), ListTask("b", 6)
    m = Mixture([a, b, a])
    ids = [m.get(i)["id"] for i in range(len(m))]
    assert len(m) == 14
    assert all(ids.count(("a", i)) == 2 for i in range(4)) and all(ids.count(("b", i)) == 1 for i in range(6))


# ----- SmolTalk -----

def test_smoltalk_role_check():
    assert valid_roles(["user", "assistant"])
    assert valid_roles(["system", "user", "assistant", "user", "assistant"])
    assert not valid_roles(["user"])                                   # nothing to learn
    assert not valid_roles(["user", "assistant", "user"])              # ends on the user
    assert not valid_roles(["assistant", "user"])                      # wrong start
    assert not valid_roles(["user", "user", "assistant", "assistant"])
    assert not valid_roles(["system", "system", "user", "assistant"])  # only one system message


# ----- MMLU / ARC -----

def test_mmlu_format():
    row = {"question": "What is 2+2?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"}
    ex = mmlu_conversation(row)
    user, assistant = ex["messages"][0]["content"], ex["messages"][1]["content"]
    assert user == "What is 2+2?\n\nA. 3\nB. 4\nC. 5\nD. 6\n\nAnswer with the letter of the correct choice."
    assert assistant == "B" == ex["answer"] and ex["letters"] == ["A", "B", "C", "D"] and ex["subject"] == "math"
    assert mmlu_conversation({"train": row})["answer"] == "B"  # nested auxiliary_train rows


def test_arc_labels_are_normalized():
    assert normalize_label("1") == "A" and normalize_label("4") == "D" and normalize_label("C") == "C"
    row = {"question": "Q?", "choices": {"label": ["1", "2", "3"], "text": ["x", "y", "z"]}, "answerKey": "3"}
    ex = arc_conversation(row)
    assert ex["letters"] == ["A", "B", "C"] and ex["answer"] == "C" == ex["messages"][-1]["content"]
    assert "C. z" in ex["messages"][0]["content"] and "D." not in ex["messages"][0]["content"]
    row5 = {"question": "Q?", "choices": {"label": list("ABCDE"), "text": list("vwxyz")}, "answerKey": "E"}
    assert arc_conversation(row5)["letters"] == list("ABCDE")


# ----- GSM8K -----

def test_gsm8k_calculator_calls_become_parts():
    parts = parse_solution(GSM_ROW["answer"])
    assert [p["type"] for p in parts] == ["text", "python", "python_output", "text", "python", "python_output", "text"]
    assert parts[1]["text"] == "12/60" and parts[2]["text"] == "0.2"
    assert parts[4]["text"] == "0.2*50" and parts[5]["text"] == "10"
    assert parts[-1]["text"].endswith("#### 10")
    # Nothing is lost: re-joining gives back the original text without the << >> markup.
    assert "".join(p["text"] for p in parts if p["type"] != "python") == \
        "Weng earns 12/60 = $0.20.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $1010.\n#### 10"
    assert parse_solution("no calls\n#### 3") == [{"type": "text", "text": "no calls\n#### 3"}]


def test_gsm8k_extract_answer():
    assert extract_answer("so 5 + 5\n#### 10") == "10"
    assert extract_answer("#### 1,234") == "1234"
    assert extract_answer("#### $ 7.50") == "7.50"
    assert extract_answer("#### -3") == "-3"
    assert extract_answer("#### 1\n#### 2") == "2"  # the last one counts
    assert extract_answer("the answer is 10") is None
    assert extract_answer("#### none") is None


def test_gsm8k_score():
    ex = gsm8k_conversation(GSM_ROW)
    assert ex["answer"] == "10"
    score = GSM8K.score  # doesn't touch self, so no need to load the dataset
    assert score(None, ex, "blah\n#### 10") == 1.0
    assert score(None, ex, "#### 10.0") == 1.0
    assert score(None, ex, "#### $10") == 1.0
    assert score(None, ex, "#### 11") == 0.0
    assert score(None, ex, "it is 10") == 0.0


# ----- Identity -----

def test_identity_is_deterministic_and_varied():
    a, b = Identity(n=300, seed=0), Identity(n=300, seed=0)
    convs = [a.get(i)["messages"] for i in range(len(a))]
    assert convs == [b.get(i)["messages"] for i in range(len(b))]
    assert convs != [Identity(n=300, seed=1).get(i)["messages"] for i in range(300)]
    assert len({c[0]["content"] for c in convs}) > 60
    assert len({c[1]["content"] for c in convs}) > 40
    two_turn = sum(len(c) == 4 for c in convs) / len(convs)
    assert 0.07 < two_turn < 0.25
    assert len(Identity(n=50, start=10, stop=20)) == 10


def test_identity_templates():
    assert sum(len(questions) for questions, _ in INTENTS.values()) >= 30
    assert all(len(answers) >= 5 for _, answers in INTENTS.values())
    for i in range(500):  # roles alternate and every slot got filled
        for k, m in enumerate(Identity(n=500).get(i)["messages"]):
            assert m["role"] == ("user", "assistant")[k % 2] and "{" not in m["content"]


# ----- Spelling -----

def test_word_filter_and_split():
    words = filter_words(WORDS)
    assert "Capital" not in words and "it" not in words and "toolongwordforus" not in words
    assert "café" not in words and "word1" not in words and "apple" in words and words == sorted(words)
    train = SimpleSpelling(n=5, split="train", words=WORDS).words
    test = SimpleSpelling(n=5, split="test", words=WORDS + ["abc", "abd", "abe", "abf"]).words
    assert not set(train) & set(test)
    assert all(not is_test_word(w) for w in train) and all(is_test_word(w) for w in test)


def test_simple_spelling():
    t = SimpleSpelling(n=50, split="train", seed=3, words=WORDS)
    assert [t.get(i) for i in range(50)] == [SimpleSpelling(n=50, split="train", seed=3, words=WORDS).get(i) for i in range(50)]
    for i in range(50):
        user, assistant = (m["content"] for m in t.get(i)["messages"])
        word = assistant.replace(",", "")
        assert word in t.words and word in user and assistant == ",".join(word)


def test_spelling_bee():
    t = SpellingBee(n=200, split="train", seed=0, words=WORDS)
    zeros = 0
    for i in range(200):
        ex = t.get(i)
        parts = ex["messages"][1]["content"]
        assert [p["type"] for p in parts] == ["text", "python", "python_output", "text"]
        word, letter = parts[1]["text"].split('"')[1], parts[1]["text"].split('"')[3]
        assert ex["answer"] == word.count(letter) and parts[2]["text"] == str(ex["answer"])
        assert parts[-1]["text"] == f"\nThe answer is {ex['answer']}."
        assert f"{letter} ({ex['answer']})" in parts[0]["text"] or ex["answer"] == 0  # the running count ends right
        full = "".join(p["text"] for p in parts)
        assert t.score(ex, full) == 1.0 and t.score(ex, full + " or maybe 99") == 0.0
        zeros += ex["answer"] == 0
    assert 0 < zeros < 100
    assert t.score({"answer": 3}, "no idea") == 0.0


# ----- everything renders -----

def _tokenizer():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tokenizer")
    if not os.path.exists(os.path.join(path, "tokenizer.pkl")):
        pytest.skip("no trained tokenizer at tokenizer/tokenizer.pkl")
    from ashlm.tokenizer import Tokenizer
    return Tokenizer.load(path)


def test_every_task_renders_with_sensible_masks():
    tok = _tokenizer()
    examples = [Identity(n=20).get(i) for i in range(20)]
    examples += [SimpleSpelling(n=10, words=WORDS).get(i) for i in range(10)]
    examples += [SpellingBee(n=10, words=WORDS).get(i) for i in range(10)]
    examples += [gsm8k_conversation(GSM_ROW),
                 mmlu_conversation({"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1}),
                 {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                               {"role": "assistant", "content": "Hello!"}]}]
    assistant_start, assistant_end = tok.special_id("<|assistant_start|>"), tok.special_id("<|assistant_end|>")
    output_start = tok.special_id("<|output_start|>")
    for ex in examples:
        ids, mask = render(tok, ex["messages"])
        assert len(ids) == len(mask) and ids[0] == tok.bos_id and mask[0] == 0
        assert ids[-1] == assistant_end and mask[-1] == 1
        assert all(m == 0 for t, m in zip(ids, mask) if t in (assistant_start, output_start))
        assert 0 < sum(mask) < len(mask)
    # A categorical answer is exactly one graded letter token plus <|assistant_end|>.
    ids, mask = render(tok, examples[-2]["messages"])
    graded = [t for t, m in zip(ids, mask) if m]
    assert graded == [tok.encode("B")[0], assistant_end] and len(tok.encode("B")) == 1


def test_arithmetic_examples_are_correct_and_deterministic():
    from ashlm.engine import calculator
    from ashlm.tasks import Arithmetic

    task = Arithmetic(n=300, seed=0)
    assert task.get(5) == Arithmetic(n=300, seed=0).get(5)
    for i in range(len(task)):
        ex = task.get(i)
        call, output, text = ex["messages"][1]["content"]
        assert call["type"] == "python" and output["type"] == "python_output"
        assert calculator(call["text"]) == output["text"] == ex["answer"]  # the recorded result is the real one
        assert text["text"].endswith(f"= {ex['answer']}.")
        assert task.score(ex, text["text"]) == 1.0
        assert task.score(ex, "I think it is 7") == float(ex["answer"] == "7")

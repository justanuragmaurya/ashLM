"""Data loader tests on tiny made-up Parquet shards (offline, CPU, about a second).

Every document gets a unique text, so its token list identifies it. That lets the tests take a batch
apart again: split each row at its BOS tokens and check each piece against the real documents.
"""

import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ashlm.dataloader import PretrainLoader, _DocBuffer
from ashlm.dataset import VAL_SHARD, data_dir, iter_text_batches, shard_name
from ashlm.tokenizer import Tokenizer

NUM_TRAIN_SHARDS = 3
GROUPS_PER_SHARD = 4
DOCS_PER_GROUP = 16
B, T = 4, 32
WORDS = "the cat dog sat on a mat log ran fast slow red blue big small and then it was".split()


def make_text(rng: random.Random, shard: int, group: int, i: int) -> str:
    # The id makes every text unique; the random length (3..60 words) makes some documents longer
    # than a row (T+1 = 33 tokens), so cropping really happens.
    words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 60)))
    return f"doc {shard} {group} {i}: {words}"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Write the shards once per module; return {text: (shard, group)} and the tokenizer."""
    base = tmp_path_factory.mktemp("ashlm_base")
    rng = random.Random(0)
    where = {}
    mp = pytest.MonkeyPatch()
    mp.setenv("ASHLM_BASE_DIR", str(base))
    for shard in list(range(NUM_TRAIN_SHARDS)) + [VAL_SHARD]:
        groups = 2 if shard == VAL_SHARD else GROUPS_PER_SHARD
        texts = []
        for group in range(groups):
            for i in range(DOCS_PER_GROUP):
                texts.append(make_text(rng, shard, group, i))
                where[texts[-1]] = (shard, group)
        table = pa.table({"text": texts})
        pq.write_table(table, f"{data_dir()}/{shard_name(shard)}", row_group_size=DOCS_PER_GROUP)
    tok = Tokenizer.train(iter(list(where)), 320)  # tiny corpus: BPE stops early, that's fine
    yield base, where, tok
    mp.undo()


@pytest.fixture
def env(corpus, monkeypatch):
    base, where, tok = corpus
    monkeypatch.setenv("ASHLM_BASE_DIR", str(base))
    # tokens -> (shard, group, text) for every document, BOS included, as the loader sees them
    docs = {tuple(tok.encode(text, bos=True)): (*pos, text) for text, pos in where.items()}
    return tok, docs


def loader(tok, **kwargs) -> PretrainLoader:
    kwargs = {"batch_size": B, "seq_len": T, "buffer_docs": 8, "tokenizer_threads": 1, **kwargs}
    return PretrainLoader(tok, **kwargs)


def take(it, n):
    """n batches as (rows, state), cloning each row: the loader reuses its tensors every step."""
    out = []
    for _ in range(n):
        inputs, targets, state = next(it)
        rows = torch.cat([inputs, targets[:, -1:]], dim=1).clone()  # the full T+1 token row
        out.append((rows, state))
    return out


def pieces(row: list[int], bos: int) -> list[list[int]]:
    """Split a row at BOS tokens into one piece per document."""
    starts = [i for i, t in enumerate(row) if t == bos]
    return [row[a:b] for a, b in zip(starts, starts[1:] + [len(row)])]


def identify(rows, tok, docs) -> list[tuple]:
    """Check every piece of every row is a real document (whole, or cropped only at the row's end);
    return the (shard, group, text) of each whole document, in order."""
    found = []
    for row in rows:
        row = row.tolist()
        assert row[0] == tok.bos_id, "every row must start with a document's BOS"
        parts = pieces(row, tok.bos_id)
        for k, part in enumerate(parts):
            last = k == len(parts) - 1
            if tuple(part) in docs:
                found.append(docs[tuple(part)])
            else:
                # Only the last piece of a row may be a cropped document: a prefix of a real one.
                assert last, f"piece {k} of {len(parts)} is not a whole document"
                assert any(d[: len(part)] == tuple(part) for d in docs), "cropped piece is not a real prefix"
    return found


def test_shapes_and_shift(env):
    tok, _ = env
    inputs, targets, state = next(loader(tok))
    assert inputs.shape == targets.shape == (B, T)
    assert inputs.dtype == targets.dtype == torch.int64
    assert torch.equal(inputs[:, 1:], targets[:, :-1])  # targets are inputs moved one step left
    assert json.loads(json.dumps(state)) == state  # plain JSON data, saveable in a checkpoint


def test_rows_are_real_documents_packed_whole(env):
    tok, docs = env
    batches = take(loader(tok), 10)
    found = identify([r for rows, _ in batches for r in rows], tok, docs)
    assert len(found) == len(set(found)), "a document was used twice"
    all_tokens = torch.cat([rows.flatten() for rows, _ in batches])
    assert ((0 <= all_tokens) & (all_tokens < tok.vocab_size)).all()


def test_best_fit_choices():
    buf = _DocBuffer()
    for n in [5, 9, 3, 9, 12]:
        buf.add(list(range(n)))
    assert len(buf.pop_largest_that_fits(10)) == 9
    assert len(buf.pop_largest_that_fits(10)) == 9  # the second length-9 document
    assert len(buf.pop_largest_that_fits(10)) == 5
    assert buf.pop_largest_that_fits(2) is None  # nothing fits: the caller must crop
    assert len(buf.pop_shortest()) == 3
    assert buf.count == 1 and buf.lengths == [12]


def test_ranks_never_share_documents(env):
    tok, docs = env
    seen = []
    for rank in range(2):
        rows = [r for rs, _ in take(loader(tok, rank=rank, world_size=2), 8) for r in rs]
        found = identify(rows, tok, docs)
        seen.append({text for *_, text in found})
        # Row groups are dealt round-robin: global group number = shard * groups + group.
        assert all((shard * GROUPS_PER_SHARD + group) % 2 == rank for shard, group, _ in found)
    assert seen[0] and seen[1] and not seen[0] & seen[1]


@pytest.mark.parametrize("rank,world_size", [(0, 1), (1, 2)])
def test_resume_continues_after_saved_position(env, rank, world_size):
    tok, docs = env
    first = take(loader(tok, rank=rank, world_size=world_size), 3)
    state = first[-1][1]
    saved = (state["shard"], state["row_group"])
    before = identify([r for rows, _ in first for r in rows], tok, docs)
    assert all((s, g) <= saved for s, g, _ in before)  # the state covers everything already used

    resumed = take(loader(tok, rank=rank, world_size=world_size, resume_state=state), 3)
    after = identify([r for rows, _ in resumed for r in rows], tok, docs)
    assert after and all((s, g) > saved for s, g, _ in after), "resumed loader re-read old row groups"
    assert not {t for *_, t in before} & {t for *_, t in after}
    assert resumed[-1][1]["epoch"] == state["epoch"] == 1


def test_epoch_wraparound(env, capsys):
    tok, docs = env
    it = loader(tok)
    for _ in range(500):
        inputs, targets, state = next(it)
        if state["epoch"] == 2:
            break
    assert state["epoch"] == 2
    assert "WARNING" in capsys.readouterr().out
    # The new epoch reads from the start again: its row groups are the earliest ones.
    assert (state["shard"], state["row_group"]) < (1, 0)


def test_resume_at_the_very_end_starts_next_epoch(env):
    tok, _ = env
    end = {"shard": NUM_TRAIN_SHARDS - 1, "row_group": GROUPS_PER_SHARD - 1, "epoch": 1}
    _, _, state = next(loader(tok, resume_state=end))
    assert state["epoch"] == 2 and (state["shard"], state["row_group"]) == (0, 0)


def test_val_split_reads_only_the_val_shard(env):
    tok, docs = env
    rows = [r for rs, _ in take(loader(tok, split="val"), 3) for r in rs]
    found = identify(rows, tok, docs)
    assert found and all(shard == VAL_SHARD for shard, _, _ in found)


def test_iter_text_batches_after_skips_the_position_itself(env):
    positions = [pos for _, pos in iter_text_batches("train", after=(1, 2))]
    assert positions[0] == (1, 3) and (1, 2) not in positions
    positions = [pos for _, pos in iter_text_batches("train", start=(1, 2))]
    assert positions[0] == (1, 2)  # `start` keeps its old meaning: from this position on

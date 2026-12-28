"""The Hugging Face release format: export a tiny checkpoint, load it back, get identical outputs."""

import json

import torch

from ashlm import checkpoint, hub
from ashlm.model import GPT, ModelConfig
from ashlm.tokenizer import Tokenizer
from tests.test_tokenizer import CORPUS, VOCAB


def test_tiktoken_file_round_trip(tmp_path):
    tok = Tokenizer.train(iter(CORPUS), VOCAB)
    tok.save_tiktoken(str(tmp_path))
    back = Tokenizer.load(str(tmp_path))  # no tokenizer.pkl here, so it must read the text file
    text = "The cat sat on the mat. 1234567 <|assistant_end|>"
    assert back.encode(text) == tok.encode(text)
    assert back.special_id("<|assistant_end|>") == tok.special_id("<|assistant_end|>")
    assert back.vocab_size == tok.vocab_size


def test_export_and_load_give_the_same_model(tmp_path):
    tok = Tokenizer.train(iter(CORPUS), VOCAB)
    tok.save(str(tmp_path / "tokenizer"))
    torch.manual_seed(0)
    config = ModelConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, vocab_size=tok.vocab_size,
                         sequence_len=128, short_window=8)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.1)
    meta = {"model_config": vars(config) | {}, "stage": "rl", "source": {"stage": "sft"}}
    checkpoint.save(str(tmp_path / "ckpt"), 7, model, None, meta, rank=0)

    out = hub.export(str(tmp_path / "ckpt"), str(tmp_path / "tokenizer"), str(tmp_path / "release"))
    assert sorted(p.name for p in (tmp_path / "release").iterdir()) == sorted(hub.FILES)
    saved = json.loads((tmp_path / "release" / "config.json").read_text())
    assert saved["step"] == 7 and saved["stage"] == "rl"

    loaded, tok2, _ = hub.load(out)
    ids = torch.tensor([tok.encode("The cat sat on the", bos=True)])
    with torch.no_grad():
        assert torch.equal(model.eval()(ids), loaded.eval()(ids))
    assert tok2.encode("the mat") == tok.encode("the mat")

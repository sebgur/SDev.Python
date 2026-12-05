import math
import numpy as np
import pytest
import torch
from torch import nn
import tiktoken
from unittest.mock import MagicMock
from sdevpy.llms.gpt import attention as att
from sdevpy.llms.gpt import gpt
from sdevpy.llms.gpt import textgen as tg
from sdevpy.llms.gpt import training as trn
from sdevpy.llms.gpt.datasetloader import GPTDataset, create_dataloader
from sdevpy.tests import conftest as tst
from sdevpy.llms.gpt_model import GptModel


def test_gpt_training():
    test_path = tst.calibdata_path() / "gpt" / "gpt2-test"
    repo_config = {"type": "gpt", "name": "gpt2-test", "path": test_path}
    # print(test_path)

    data_file = tst.dataset_path() / "llms" / "the-verdict.txt"
    with open(data_file, encoding="utf-8") as f:
        text_data = f.read()

    # print(text_data)

    model = GptModel(repo_config)
    model.load()

    model.train(text_data)

    # print("Testing pretrained")
    response = model.respond_prompt("Why is the sky green?")
    model.unload()

    # print(response)
    test = response[:15]
    ref = "was his--.\n the"
    # print("Test")
    # print(test)
    # print(ref)
    # print(len(test))
    # print(len(ref))
    # for t, r in zip(test, ref):
    #     print(f"{t}/{r}")
    assert test == ref


# ---------------------------------------------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------------------------------------------
TINY_CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 8, "n_heads": 2, "n_layers": 2,
            "drop_rate": 0.0, "qkv_bias": True}
SAMPLE_TEXT = ("I had always thought Jack Gisburn rather a cheap genius. It was no great surprise to me "
               "to hear that, in the height of his glory, he had dropped his painting! Why did he do it? ") * 6


@pytest.fixture(scope="module")
def tokenizer():
    return tiktoken.get_encoding("gpt2")


def _tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    model = gpt.GptTransformer({**TINY_CFG, **overrides})
    model.eval()
    return model


class _ScriptedModel(nn.Module):
    """ Returns logits whose argmax at the last position follows a fixed script of token ids """
    def __init__(self, script, vocab_size=10):
        super().__init__()
        self.script = list(script)
        self.vocab_size = vocab_size
        self.calls = []

    def forward(self, idx):
        self.calls.append(idx.clone())
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab_size)
        logits[:, -1, self.script[len(self.calls) - 1]] = 10.0
        return logits


def _gpt2_params_from(model):
    """ Inverse of gpt.load_weights: export a model's weights in the GPT-2 checkpoint layout """
    def npy(t):
        return t.detach().numpy().copy()

    blocks = []
    for blk in model.trf_blocks:
        a = blk.att
        blocks.append({
            "attn": {"c_attn": {"w": np.concatenate([npy(a.W_query.weight.T), npy(a.W_key.weight.T),
                                                     npy(a.W_value.weight.T)], axis=-1),
                                "b": np.concatenate([npy(a.W_query.bias), npy(a.W_key.bias), npy(a.W_value.bias)])},
                     "c_proj": {"w": npy(a.out_proj.weight.T), "b": npy(a.out_proj.bias)}},
            "mlp": {"c_fc": {"w": npy(blk.ff.layers[0].weight.T), "b": npy(blk.ff.layers[0].bias)},
                    "c_proj": {"w": npy(blk.ff.layers[2].weight.T), "b": npy(blk.ff.layers[2].bias)}},
            "ln_1": {"g": npy(blk.norm1.scale), "b": npy(blk.norm1.shift)},
            "ln_2": {"g": npy(blk.norm2.scale), "b": npy(blk.norm2.shift)},
        })
    return {"wte": npy(model.tok_emb.weight), "wpe": npy(model.pos_emb.weight), "blocks": blocks,
            "g": npy(model.final_norm.scale), "b": npy(model.final_norm.shift)}


# ---------------------------------------------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------------------------------------------
def _reference_causal_attention(x, w_q, w_k, w_v):
    """ Plain loop implementation of single-head causal attention, x: (T, d_in), w_*: (d_in, d_out) """
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    out = torch.zeros(x.shape[0], w_v.shape[1])
    for i in range(x.shape[0]):
        scores = q[i] @ k[:i + 1].T / math.sqrt(k.shape[1])
        out[i] = torch.softmax(scores, dim=-1) @ v[:i + 1]
    return out


def test_causal_attention_matches_reference():
    torch.manual_seed(0)
    ca = att.CausalAttention(d_in=4, d_out=3, context_length=6, dropout=0.0)
    x = torch.randn(2, 5, 4)
    out = ca(x)
    assert out.shape == (2, 5, 3)
    for b in range(2):
        ref = _reference_causal_attention(x[b], ca.W_query.weight.T, ca.W_key.weight.T, ca.W_value.weight.T)
        torch.testing.assert_close(out[b], ref)


def test_causal_attention_is_causal():
    torch.manual_seed(0)
    ca = att.CausalAttention(d_in=4, d_out=3, context_length=6, dropout=0.0)
    x = torch.randn(1, 5, 4)
    x2 = x.clone()
    x2[:, 3:] += 10.0  # Changing future tokens must not affect earlier outputs
    torch.testing.assert_close(ca(x)[:, :3], ca(x2)[:, :3])


def test_multihead_wrapper_concatenates_heads():
    torch.manual_seed(0)
    mhw = att.MultiHeadAttentionWrapper(d_in=4, d_out=3, context_length=6, dropout=0.0, num_heads=2)
    x = torch.randn(2, 5, 4)
    out = mhw(x)
    assert out.shape == (2, 5, 6)
    torch.testing.assert_close(out[..., :3], mhw.heads[0](x))
    torch.testing.assert_close(out[..., 3:], mhw.heads[1](x))


def test_multihead_attention_matches_per_head_reference():
    torch.manual_seed(0)
    d_in, d_out, n_heads, n_tok = 4, 6, 3, 5
    mha = att.MultiHeadAttention(d_in, d_out, context_length=8, dropout=0.0, num_heads=n_heads, qkv_bias=False)
    x = torch.randn(2, n_tok, d_in)
    out = mha(x)
    assert out.shape == (2, n_tok, d_out)

    hd = d_out // n_heads
    w_q, w_k, w_v = mha.W_query.weight.T, mha.W_key.weight.T, mha.W_value.weight.T
    for b in range(2):
        heads = [_reference_causal_attention(x[b], w_q[:, h * hd:(h + 1) * hd], w_k[:, h * hd:(h + 1) * hd],
                                             w_v[:, h * hd:(h + 1) * hd]) for h in range(n_heads)]
        ref = mha.out_proj(torch.cat(heads, dim=-1))
        torch.testing.assert_close(out[b], ref)


def test_multihead_attention_validation_and_bias():
    with pytest.raises(AssertionError, match="divisible"):
        att.MultiHeadAttention(4, 5, context_length=8, dropout=0.0, num_heads=2)
    mha = att.MultiHeadAttention(4, 6, context_length=8, dropout=0.0, num_heads=2, qkv_bias=True)
    assert mha.head_dim == 3
    assert mha.W_query.bias is not None
    assert att.MultiHeadAttention(4, 6, 8, 0.0, 2).W_query.bias is None
    assert mha.mask.shape == (8, 8) and torch.equal(mha.mask, torch.triu(torch.ones(8, 8), diagonal=1))


def test_multihead_attention_longer_than_context_fails():
    mha = att.MultiHeadAttention(4, 4, context_length=3, dropout=0.0, num_heads=2)
    with pytest.raises(RuntimeError):
        mha(torch.randn(1, 4, 4))


def test_self_attention_v1_and_v2():
    torch.manual_seed(0)
    x = torch.randn(5, 4)
    v1 = att.SelfAttentionV1(4, 3)
    w_q, w_k, w_v = v1.W_query, v1.W_key, v1.W_value
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    ref = torch.softmax(q @ k.T / math.sqrt(3), dim=-1) @ v  # Not causal
    torch.testing.assert_close(v1(x), ref)

    v2 = att.SelfAttentionV2(4, 3)
    with torch.no_grad():  # Same weights -> same output (nn.Linear stores the transpose)
        v2.W_query.weight.copy_(w_q.T)
        v2.W_key.weight.copy_(w_k.T)
        v2.W_value.weight.copy_(w_v.T)
    torch.testing.assert_close(v2(x), ref)


# ---------------------------------------------------------------------------------------------------------------
# datasetloader
# ---------------------------------------------------------------------------------------------------------------
class _CharTokenizer:
    def encode(self, txt):
        return [ord(c) for c in txt]


def test_gpt_dataset_windows():
    ds = GPTDataset("abcdefghij", _CharTokenizer(), max_length=4, stride=3)
    assert ds.text_size() == 10
    starts = [0, 3]  # range(0, 10 - 4, 3)
    assert len(ds) == len(starts)
    for n, i in enumerate(starts):
        x, y = ds[n]
        assert x.tolist() == [ord(c) for c in "abcdefghij"[i:i + 4]]
        assert y.tolist() == [ord(c) for c in "abcdefghij"[i + 1:i + 5]]


def test_gpt_dataset_text_too_short():
    ds = GPTDataset("abcd", _CharTokenizer(), max_length=4, stride=1)
    assert len(ds) == 0 and ds.text_size() == 4


def test_create_dataloader(tokenizer):
    loader = create_dataloader(SAMPLE_TEXT, batch_size=3, max_length=8, stride=8, shuffle=False, drop_last=True)
    n_tokens = len(tokenizer.encode(SAMPLE_TEXT))
    n_windows = len(range(0, n_tokens - 8, 8))
    assert len(loader) == n_windows // 3

    x, y = next(iter(loader))
    assert x.shape == y.shape == (3, 8)
    torch.testing.assert_close(x[:, 1:], y[:, :-1])  # Targets are inputs shifted by one token
    assert tokenizer.decode(x[0].tolist()) == tokenizer.decode(tokenizer.encode(SAMPLE_TEXT)[:8])


def test_create_dataloader_keep_last(tokenizer):
    full = create_dataloader(SAMPLE_TEXT, batch_size=3, max_length=8, stride=8, shuffle=False, drop_last=False)
    dropped = create_dataloader(SAMPLE_TEXT, batch_size=3, max_length=8, stride=8, shuffle=False, drop_last=True)
    assert len(full) == math.ceil(len(full.dataset) / 3)
    assert len(dropped) == len(full.dataset) // 3


# ---------------------------------------------------------------------------------------------------------------
# gpt (model components)
# ---------------------------------------------------------------------------------------------------------------
def test_gelu_matches_torch_tanh_approximation():
    x = torch.linspace(-5.0, 5.0, 101)
    torch.testing.assert_close(gpt.GELU()(x), nn.GELU(approximate='tanh')(x))


def test_layernorm():
    torch.manual_seed(0)
    ln = gpt.LayerNorm(6)
    x = torch.randn(3, 4, 6) * 5.0 + 2.0
    out = ln(x)
    torch.testing.assert_close(out.mean(dim=-1), torch.zeros(3, 4), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.var(dim=-1, unbiased=False), torch.ones(3, 4), atol=1e-3, rtol=0)
    torch.testing.assert_close(out, nn.functional.layer_norm(x, (6,), eps=1e-5))

    with torch.no_grad():
        ln.scale.fill_(2.0)
        ln.shift.fill_(-1.0)
    torch.testing.assert_close(ln(x), 2.0 * out - 1.0)


def test_feedforward_structure():
    ff = gpt.FeedForward(TINY_CFG)
    lin1, act, lin2 = ff.layers
    assert (lin1.in_features, lin1.out_features) == (8, 32)
    assert isinstance(act, gpt.GELU)
    assert (lin2.in_features, lin2.out_features) == (32, 8)
    x = torch.randn(2, 3, 8)
    torch.testing.assert_close(ff(x), lin2(act(lin1(x))))


def test_transformer_block_residuals():
    torch.manual_seed(0)
    blk = gpt.TransformerBlock(TINY_CFG)
    blk.eval()
    x = torch.randn(2, 5, 8)
    h = x + blk.att(blk.norm1(x))
    torch.testing.assert_close(blk(x), h + blk.ff(blk.norm2(h)))


def test_gpt_transformer_shapes_and_params():
    model = _tiny_model()
    idx = torch.randint(0, 50, (3, 6))
    assert model(idx).shape == (3, 6, 50)
    assert len(model.trf_blocks) == 2
    assert model.config == TINY_CFG
    assert model.out_head.bias is None


def test_gpt_transformer_is_causal():
    model = _tiny_model()
    idx = torch.randint(0, 50, (1, 6))
    idx2 = idx.clone()
    idx2[0, 4:] = (idx2[0, 4:] + 1) % 50
    torch.testing.assert_close(model(idx)[:, :4], model(idx2)[:, :4])


def test_gpt_transformer_dropout_only_in_train_mode():
    model = _tiny_model(drop_rate=0.5)
    idx = torch.randint(0, 50, (2, 6))
    torch.testing.assert_close(model(idx), model(idx))
    model.train()
    assert not torch.allclose(model(idx), model(idx))


def test_assign():
    p = gpt.assign(torch.zeros(2, 3), np.arange(6.0).reshape(2, 3))
    assert isinstance(p, nn.Parameter) and p.requires_grad
    torch.testing.assert_close(p, torch.arange(6.0, dtype=torch.float64).reshape(2, 3))
    with pytest.raises(ValueError, match="Shape mismatch"):
        gpt.assign(torch.zeros(2, 3), np.zeros((3, 2)))


def test_load_weights_roundtrip():
    src = _tiny_model(seed=1)
    # load_weights ties out_head to wte, so make the source tied too before comparing outputs
    with torch.no_grad():
        src.out_head.weight.copy_(src.tok_emb.weight)
    params = _gpt2_params_from(src)

    dst = _tiny_model(seed=2)
    gpt.load_weights(dst, params)
    idx = torch.randint(0, 50, (2, 6))
    torch.testing.assert_close(dst(idx), src(idx))
    torch.testing.assert_close(dst.out_head.weight, dst.tok_emb.weight)


def test_load_weights_shape_mismatch():
    params = _gpt2_params_from(_tiny_model())
    params["wpe"] = params["wpe"][:-1]
    with pytest.raises(ValueError, match="Shape mismatch"):
        gpt.load_weights(_tiny_model(), params)


def test_save_and_load_model(tmp_path):
    model = _tiny_model(seed=3)
    folder = tmp_path / "gpt"
    gpt.save_model_to_path(model, TINY_CFG, folder)
    assert (folder / "weights.pth").exists() and (folder / "config.json").exists()

    loaded = gpt.load_model_from_path(folder, device=torch.device('cpu'))
    loaded.eval()
    assert loaded.config == TINY_CFG
    idx = torch.randint(0, 50, (2, 6))
    torch.testing.assert_close(loaded(idx), model(idx))


def test_load_model_without_weights(tmp_path, caplog):
    gpt.save_model_to_path(_tiny_model(), TINY_CFG, tmp_path)
    (tmp_path / "weights.pth").unlink()
    with caplog.at_level("WARNING"):
        model = gpt.load_model_from_path(tmp_path)
    assert isinstance(model, gpt.GptTransformer)
    assert "random weight initialization" in caplog.text
    expected = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert next(model.parameters()).device.type == expected


def test_load_model_missing_config(tmp_path):
    with pytest.raises(ValueError, match="Config file not found"):
        gpt.load_model_from_path(tmp_path)


@pytest.mark.xfail(strict=True, reason="Annotated path: str|Path, but save/load use path / '...' and "
                   "path.mkdir(), so a str path fails")
def test_save_and_load_model_str_path(tmp_path):
    gpt.save_model_to_path(_tiny_model(), TINY_CFG, str(tmp_path))
    gpt.load_model_from_path(str(tmp_path))


# ---------------------------------------------------------------------------------------------------------------
# textgen
# ---------------------------------------------------------------------------------------------------------------
def test_text_token_roundtrip(tokenizer):
    ids = tg.text_to_token_ids("Hello world.<|endoftext|>", tokenizer)
    assert ids.shape[0] == 1 and ids[0, -1].item() == tokenizer.eot_token
    assert tg.token_ids_to_text(ids, tokenizer) == "Hello world.<|endoftext|>"


@pytest.mark.parametrize("start, answer, expected", [
    ("Why?", "Why?\r\n  Because. \n", "Because."),
    ("Hi", "Hi there", "there"),
    ("Q", "Q", ""),
])
def test_format_answer(start, answer, expected):
    assert tg.format_answer(start, answer) == expected


def test_next_token_greedy():
    model = _ScriptedModel([7])
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    nxt = tg.NextTokenGenerator().next(model, idx, context_size=3)
    assert nxt.tolist() == [[7]]
    assert model.calls[0].tolist() == [[3, 4, 5]]  # Truncated to the context window


def test_next_token_top_k_restricts_sampling():
    logits = torch.tensor([0.0, 5.0, 4.0, 3.0, -1.0])

    class _Fixed(nn.Module):
        def forward(self, idx):
            return logits.expand(idx.shape[0], idx.shape[1], -1)

    torch.manual_seed(0)
    gen = tg.NextTokenGenerator(top_k=2, temperature=1.0)
    draws = {gen.next(_Fixed(), torch.zeros(1, 2, dtype=torch.long), 4).item() for _ in range(200)}
    assert draws == {1, 2}


def test_next_token_temperature_sampling_is_seeded():
    model = _tiny_model()
    idx = torch.randint(0, 50, (1, 4))
    gen = tg.NextTokenGenerator(temperature=1.5)
    torch.manual_seed(5)
    a = [gen.next(model, idx, 8).item() for _ in range(10)]
    torch.manual_seed(5)
    b = [gen.next(model, idx, 8).item() for _ in range(10)]
    assert a == b and len(set(a)) > 1


@pytest.mark.xfail(strict=True, reason="top_k threshold min_val has shape (batch,) and is compared to logits "
                   "(batch, vocab) without [:, None], so batches > 1 fail to broadcast")
def test_next_token_top_k_batch():
    model = _tiny_model()
    nxt = tg.NextTokenGenerator(top_k=3).next(model, torch.randint(0, 50, (2, 4)), 8)
    assert nxt.shape == (2, 1)


def test_generate_text_simple_matches_greedy_generate():
    model = _tiny_model()
    idx = torch.randint(0, 50, (1, 3))
    simple = tg.generate_text_simple(model, idx, max_new_tokens=10, context_size=8)
    assert simple.shape == (1, 13)
    torch.testing.assert_close(simple[:, :3], idx)
    greedy = tg.generate(model, idx, max_new_tokens=10, context_size=8, token_generator=tg.NextTokenGenerator())
    torch.testing.assert_close(simple, greedy)


def test_generate_stops_at_max_sentences():
    model = _ScriptedModel([4, 1, 5, 1, 6, 1, 7])
    out = tg.generate(model, torch.tensor([[0]]), max_new_tokens=7, context_size=4,
                      token_generator=tg.NextTokenGenerator(), eos_ids=[1], max_sentences=2)
    assert out.tolist() == [[0, 4, 1, 5, 1]]  # Second end-of-sentence token is kept


def test_generate_stops_at_end_of_text():
    model = _ScriptedModel([4, 5, 9, 6])
    out = tg.generate(model, torch.tensor([[0]]), max_new_tokens=4, context_size=4,
                      token_generator=tg.NextTokenGenerator(), eos_ids=[1], eot_ids=[9])
    assert out.tolist() == [[0, 4, 5]]  # End-of-text token is not kept


def test_generate_max_new_tokens():
    model = _ScriptedModel([2, 3, 4, 5])
    out = tg.generate(model, torch.tensor([[0]]), max_new_tokens=3, context_size=4,
                      token_generator=tg.NextTokenGenerator())
    assert out.tolist() == [[0, 2, 3, 4]]


def test_chat_generator(tokenizer, capsys):
    period = tokenizer.encode(".")[0]
    word = tokenizer.encode(" yes")[0]
    model = _ScriptedModel([word, period, word, period, word], vocab_size=tokenizer.n_vocab)
    chat = tg.ChatGenerator(torch.device('cpu'), model, tokenizer, context_length=16,
                            token_generator=tg.NextTokenGenerator(), max_new_tokens=10, max_sentences=2)
    assert chat.eos_tokens == tokenizer.encode(".") + tokenizer.encode("!") + tokenizer.encode("?")
    assert chat.eot_tokens == [tokenizer.eot_token]

    out = chat.dialog("Is it")
    assert out == "Is it yes. yes."
    printed = capsys.readouterr().out
    assert "Is it" in printed and "yes. yes." in printed


# ---------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def gpt2_vocab_model():
    torch.manual_seed(0)
    return gpt.GptTransformer({**TINY_CFG, "vocab_size": 50257})


def _loaders():
    torch.manual_seed(0)
    train = create_dataloader(SAMPLE_TEXT, batch_size=2, max_length=8, stride=8, shuffle=True, drop_last=True)
    val = create_dataloader(SAMPLE_TEXT[:200], batch_size=2, max_length=8, stride=8, shuffle=False,
                            drop_last=False)
    return train, val


def test_calc_loss_batch_is_cross_entropy():
    model = _tiny_model()
    x, y = torch.randint(0, 50, (2, 6)), torch.randint(0, 50, (2, 6))
    loss = trn._calc_loss_batch(x, y, model, torch.device('cpu'))
    logits = model(x)
    log_probs = torch.log_softmax(logits, dim=-1)
    expected = -log_probs.gather(-1, y.unsqueeze(-1)).mean()
    torch.testing.assert_close(loss, expected)


def test_calc_loss_loader(gpt2_vocab_model):
    _, val = _loaders()
    cpu = torch.device('cpu')
    gpt2_vocab_model.eval()
    batch_losses = [trn._calc_loss_batch(x, y, gpt2_vocab_model, cpu).item() for x, y in val]
    assert trn.calc_loss_loader(val, gpt2_vocab_model, cpu) == pytest.approx(np.mean(batch_losses))
    assert trn.calc_loss_loader(val, gpt2_vocab_model, cpu, num_batches=1) == pytest.approx(batch_losses[0])
    assert trn.calc_loss_loader(val, gpt2_vocab_model, cpu, num_batches=99) == pytest.approx(np.mean(batch_losses))


def test_calc_loss_loader_empty():
    empty = create_dataloader("too short", batch_size=2, max_length=8, stride=8, shuffle=False)
    assert len(empty) == 0
    assert math.isnan(trn.calc_loss_loader(empty, _tiny_model(), torch.device('cpu')))


def test_train_gpt_model(gpt2_vocab_model, tokenizer, capsys):
    train, val = _loaders()
    cpu = torch.device('cpu')
    initial = trn.calc_loss_loader(train, gpt2_vocab_model, cpu)
    optimizer = torch.optim.AdamW(gpt2_vocab_model.parameters(), lr=1e-2)
    n_epochs, eval_freq = 3, 2
    train_losses, val_losses, tokens = trn.train_gpt_model(
        gpt2_vocab_model, train, val, optimizer, cpu, num_epochs=n_epochs, eval_freq=eval_freq, eval_iter=2,
        start_context="It was", tokenizer=tokenizer)

    n_steps = n_epochs * len(train)
    n_evals = len(range(0, n_steps, eval_freq))
    assert len(train_losses) == len(val_losses) == len(tokens) == n_evals
    assert tokens == [(s + 1) * 2 * 8 for s in range(0, n_steps, eval_freq)]
    assert train_losses[-1] < train_losses[0]
    assert trn.calc_loss_loader(train, gpt2_vocab_model, cpu) < initial
    assert gpt2_vocab_model.training  # Left in training mode

    printed = capsys.readouterr().out.strip().split("\n")
    assert len(printed) == n_epochs and all(line.startswith("It was") for line in printed)


def test_generate_and_print_sample(gpt2_vocab_model, tokenizer, capsys):
    gpt2_vocab_model.train()
    trn._generate_and_print_sample(gpt2_vocab_model, tokenizer, torch.device('cpu'), "Hello")
    out = capsys.readouterr().out
    assert out.startswith("Hello") and "\n" not in out.rstrip("\n")
    assert len(tokenizer.encode(out.rstrip("\n"))) >= 1
    assert gpt2_vocab_model.training


def test_plot_losses(monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    trn.plot_losses([0, 1, 2], [10, 20, 30], [3.0, 2.0, 1.5], [3.2, 2.5, 2.2])
    fig = plt.gcf()
    ax1, ax2 = fig.axes
    assert ax1.get_xlabel() == "Epochs" and ax2.get_xlabel() == "Tokens seen"
    assert [line.get_label() for line in ax1.get_lines()] == ["Training loss", "Validation loss"]
    plt.close(fig)


def test_gpt_model_chat_concatenates_message_contents(monkeypatch):
    model = GptModel({"type": "gpt", "name": "x", "path": "unused"})
    seen = {}

    def fake_respond(prompt, **kwargs):
        seen.update(prompt=prompt, kwargs=kwargs)
        return "answer"

    monkeypatch.setattr(model, "respond_prompt", fake_respond)
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user"}, {"role": "user", "content": "Why?"}]
    assert model.chat(messages, max_tokens=5) == "answer"
    assert seen == {"prompt": "Be brief.\n\nWhy?\n", "kwargs": {"max_tokens": 5}}


def test_gpt_model_load_missing_path_raises(tmp_path):
    model = GptModel({"type": "gpt", "name": "x", "path": tmp_path / "nowhere"})
    with pytest.raises(ValueError, match="Model data path not found"):
        model.load()


def test_gpt_model_load_with_explicit_device(monkeypatch, tmp_path):
    fake = MagicMock(config={'context_length': 64})
    monkeypatch.setattr(gpt, "load_model_from_path", lambda path, device: fake)
    model = GptModel({"type": "gpt", "name": "x", "path": tmp_path})
    device = torch.device('cpu')
    model.load(device=device)
    assert model.device is device and model.ctx_length == 64 and model.path == tmp_path
    fake.eval.assert_called_once()


def test_gpt_model_load_without_context_length_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(gpt, "load_model_from_path", lambda path, device: MagicMock(config={}))
    model = GptModel({"type": "gpt", "name": "x", "path": tmp_path})
    with pytest.raises(ValueError, match="No context length found"):
        model.load()

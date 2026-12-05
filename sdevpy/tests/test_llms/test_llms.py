import pytest
import logging
from types import SimpleNamespace
import torch
from unittest.mock import MagicMock, patch
from sdevpy.llms.local_model import LocalModel
from sdevpy.llms import huggingface
from sdevpy.llms.transformers_model import TransformersModel
from sdevpy.llms.llama_model import LlamaModel
from sdevpy.llms import llmfactory


class ConcreteModel(LocalModel):
    """Minimal concrete subclass for testing non-abstract LocalModel methods."""
    def respond_prompt(self, prompt, **kwargs): return ""
    def chat(self, messages, **kwargs): return ""
    def load(self, max_context_tokens=None): pass
    def unload(self): pass
    def pretty_print(self): pass


class TestLocalModelCleanResponse:
    def setup_method(self):
        self.m = ConcreteModel({})

    def test_no_transformation_needed(self):
        assert self.m.clean_response("hello") == "hello"

    def test_strips_think_block(self):
        assert self.m.clean_response("thinking</think>  actual answer  ") == "actual answer"

    def test_strips_code_fence(self):
        assert self.m.clean_response("```\nprint('hi')\n```") == "print('hi')"

    def test_strips_code_fence_with_language(self):
        assert self.m.clean_response("```python\nprint('hi')\n```") == "print('hi')"

    def test_strips_think_then_code_fence(self):
        assert self.m.clean_response("thinking</think>\n```python\ncode\n```") == "code"

    def test_empty_string(self):
        assert self.m.clean_response("") == ""


class TestLocalModelRespondInstruction:
    def test_calls_chat_with_correct_messages(self):
        m = ConcreteModel({})
        m.chat = MagicMock(return_value="answer")
        result = m.respond_instruction("sys", "user msg")
        m.chat.assert_called_once_with(
            [{"role": "system", "content": "sys"},
             {"role": "user", "content": "user msg"}]
        )
        assert result == "answer"

    def test_passes_kwargs_to_chat(self):
        m = ConcreteModel({})
        m.chat = MagicMock(return_value="ok")
        m.respond_instruction("s", "u", max_tokens=512)
        m.chat.assert_called_once_with(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            max_tokens=512,
        )


class TestLocalModelUnderlyingModel:
    def test_returns_model_attribute(self):
        m = ConcreteModel({})
        m.model = "sentinel"
        assert m.underlying_model() == "sentinel"


####### Hugging Face ##############################################################################

def _make_repo(repo_id, size_bytes):
    r = MagicMock()
    r.repo_id = repo_id
    r.size_on_disk = size_bytes
    return r


class TestListAvailableModels:
    @patch("sdevpy.llms.huggingface.scan_cache_dir")
    def test_sorted_by_size_descending(self, mock_scan):
        mock_scan.return_value.repos = [
            _make_repo("small/model", 1 * 1024**3),
            _make_repo("large/model", 4 * 1024**3),
        ]
        models = huggingface.list_available_models()
        assert models[0]["repo_id"] == "large/model"
        assert models[1]["repo_id"] == "small/model"


class TestModelLocation:
    @patch("sdevpy.llms.huggingface.constants")
    def test_returns_hf_hub_cache(self, mock_constants):
        mock_constants.HF_HUB_CACHE = "/some/cache"
        assert huggingface.model_location() == "/some/cache"


class TestListModelFiles:
    @patch("sdevpy.llms.huggingface.HfApi")
    def test_returns_file_list(self, mock_api_cls):
        mock_api_cls.return_value.list_repo_files.return_value = iter(["f1.gguf", "f2.gguf"])
        files = huggingface.list_model_files("org/repo")
        assert files == ["f1.gguf", "f2.gguf"]


#### transformers_model ###########################################################################


def _make_transformers(decoded="decoded output"):
    m = TransformersModel({"repo_id": "x/y"})
    mock_tok = MagicMock()
    mock_inputs = {"input_ids": MagicMock()}
    mock_tok.return_value.to.return_value = mock_inputs
    mock_tok.decode.return_value = decoded
    mock_tok.eos_token_id = 0
    m.tokenizer = mock_tok
    m.model = MagicMock()
    m.model.device = "cpu"
    return m


class TestTransformersModelRespondPrompt:
    def test_returns_clean_response(self):
        m = _make_transformers("plain answer")
        assert m.respond_prompt("hello") == "plain answer"

    # def test_default_generation_params(self):
    #     m = _make_transformers()
    #     m.respond_prompt("hi")
    #     _, kwargs = m.model.generate.call_args
    #     assert kwargs["max_new_tokens"] == 4096
    #     assert kwargs["temperature"] == 0.2
    #     assert kwargs["top_p"] == 0.9
    #     assert kwargs["num_beams"] == 1

    def test_kwargs_override_defaults(self):
        m = _make_transformers()
        m.respond_prompt("hi", max_tokens=128, temperature=0.9)
        _, kwargs = m.model.generate.call_args
        assert kwargs["max_new_tokens"] == 128
        assert kwargs["temperature"] == 0.9


class TestTransformersModelChat:
    def test_raises_if_no_chat_template(self):
        m = TransformersModel({"repo_id": "x/y"})
        m.tokenizer = MagicMock()
        m.tokenizer.chat_template = None
        with pytest.raises(ValueError, match="chat template"):
            m.chat([{"role": "user", "content": "hi"}])

    def test_returns_decoded_response(self):
        m = TransformersModel({"repo_id": "x/y"})
        mock_tok = MagicMock()
        mock_tok.chat_template = "tmpl"
        mock_tok.apply_chat_template.return_value = "formatted_prompt"
        mock_inputs = {"input_ids": MagicMock()}
        mock_tok.return_value.to.return_value = mock_inputs
        mock_tok.decode.return_value = "answer"
        mock_tok.eos_token_id = 0
        m.tokenizer = mock_tok
        m.model = MagicMock()
        m.model.device = "cpu"
        assert m.chat([{"role": "user", "content": "hi"}]) == "answer"


class TestTransformersModelLoad:
    @patch("sdevpy.llms.transformers_model.AutoTokenizer")
    @patch("sdevpy.llms.transformers_model.AutoModelForCausalLM")
    @patch("sdevpy.llms.transformers_model.AutoConfig")
    def test_loads_model_and_tokenizer(self, mock_cfg, mock_model_cls, mock_tok_cls):
        m = TransformersModel({"repo_id": "x/y"})
        m.load()
        mock_cfg.from_pretrained.assert_called_once_with("x/y")
        mock_model_cls.from_pretrained.assert_called_once()
        mock_tok_cls.from_pretrained.assert_called_once_with("x/y")

    @patch("sdevpy.llms.transformers_model.AutoTokenizer")
    @patch("sdevpy.llms.transformers_model.AutoModelForCausalLM")
    @patch("sdevpy.llms.transformers_model.AutoConfig")
    def test_sets_max_position_embeddings(self, mock_cfg, mock_model_cls, mock_tok_cls):
        cfg_obj = MagicMock()
        mock_cfg.from_pretrained.return_value = cfg_obj
        m = TransformersModel({"repo_id": "x/y"})
        m.load(max_context_tokens=2048)
        assert cfg_obj.max_position_embeddings == 2048


class TestTransformersModelUnload:
    @patch("sdevpy.llms.transformers_model.gc")
    @patch("sdevpy.llms.transformers_model.torch")
    def test_calls_gc_collect(self, mock_torch, mock_gc):
        mock_torch.cuda.is_available.return_value = False
        m = TransformersModel({})
        m.model = MagicMock()
        m.tokenizer = MagicMock()
        m.unload()
        mock_gc.collect.assert_called_once()

    @patch("sdevpy.llms.transformers_model.gc")
    @patch("sdevpy.llms.transformers_model.torch")
    def test_clears_cuda_cache_when_available(self, mock_torch, mock_gc):
        mock_torch.cuda.is_available.return_value = True
        m = TransformersModel({})
        m.model = MagicMock()
        m.tokenizer = MagicMock()
        m.unload()
        mock_torch.cuda.empty_cache.assert_called_once()


#### llama_model ##################################################################################

def _make_llama(response_text="llama answer"):
    m = LlamaModel({"repo_id": "org/repo", "filename": "model.gguf"})
    mock_llm = MagicMock()
    mock_llm.create_chat_completion.return_value = {
        "choices": [{"message": {"content": response_text}}]
    }
    m.model = mock_llm
    return m


class TestLlamaModelRespondPrompt:
    def test_returns_response(self):
        assert _make_llama("sky is blue").respond_prompt("Why?") == "sky is blue"

    def test_no_think_appended_by_default(self):
        m = _make_llama()
        m.respond_prompt("question")
        sent = m.model.create_chat_completion.call_args[1]["messages"]
        assert sent[-1]["content"].endswith("\n/no_think")

    def test_no_think_not_appended_when_thinking_enabled(self):
        m = _make_llama()
        m.respond_prompt("question", enable_thinking=True)
        sent = m.model.create_chat_completion.call_args[1]["messages"]
        assert not sent[-1]["content"].endswith("\n/no_think")

    def test_max_tokens_none_becomes_minus_one(self):
        m = _make_llama()
        m.respond_prompt("q", max_tokens=None)
        assert m.model.create_chat_completion.call_args[1]["max_tokens"] == -1

    # def test_default_max_tokens_is_4096(self):
    #     m = _make_llama()
    #     m.respond_prompt("q")
    #     assert m.model.create_chat_completion.call_args[1]["max_tokens"] == 4096


class TestLlamaModelChat:
    def test_returns_response(self):
        m = _make_llama("chat answer")
        assert m.chat([{"role": "user", "content": "hello"}]) == "chat answer"

    def test_no_think_appended_to_last_user_message(self):
        m = _make_llama()
        m.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
        sent = m.model.create_chat_completion.call_args[1]["messages"]
        assert sent[-1]["content"].endswith("\n/no_think")

    def test_original_messages_not_mutated(self):
        m = _make_llama()
        original = [{"role": "user", "content": "hi"}]
        m.chat(original)
        assert original[0]["content"] == "hi"

    def test_max_tokens_none_becomes_minus_one(self):
        m = _make_llama()
        m.chat([{"role": "user", "content": "q"}], max_tokens=None)
        assert m.model.create_chat_completion.call_args[1]["max_tokens"] == -1


class TestLlamaModelLoad:
    @patch("sdevpy.llms.llama_model.Llama")
    def test_calls_from_pretrained_with_defaults(self, mock_llama_cls):
        m = LlamaModel({"repo_id": "org/repo", "filename": "m.gguf"})
        m.load()
        mock_llama_cls.from_pretrained.assert_called_once_with(
            repo_id="org/repo", filename="m.gguf", n_ctx=0, n_gpu_layers=-1, verbose=False
        )


class TestLlamaModelUnload:
    def test_calls_gc_collect(self):
        m = LlamaModel({})
        m.model = MagicMock()
        with patch("sdevpy.llms.llama_model.gc") as mock_gc:
            m.unload()
            mock_gc.collect.assert_called_once()


#### llmfactory ###################################################################################

class TestReadLlmConfig:
    def test_reads_config_and_returns_dict(self):
        config = llmfactory.read_llm_config()
        assert isinstance(config, dict)
        assert len(config) > 0

    def test_raises_for_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            llmfactory.read_llm_config(folder=str(tmp_path))


class TestGetLlmConfig:
    def test_returns_config_for_valid_id(self):
        config = llmfactory.get_llm_config("tiny-gpt2")
        assert config["type"] == "transformers"
        assert "repo_id" in config

class TestListModels:
    @patch("sdevpy.llms.llmfactory.huggingface.list_available_models", return_value=[])
    def test_returns_list_of_strings(self, _):
        models = llmfactory.list_models()
        assert isinstance(models, list)
        assert all(isinstance(n, str) for n in models)

    @patch("sdevpy.llms.llmfactory.huggingface.list_available_models", return_value=[])
    def test_contains_configured_model(self, _):
        assert "tiny-gpt2" in llmfactory.list_models()


class TestFromPretrained:
    @patch("sdevpy.llms.llmfactory.TransformersModel")
    def test_creates_transformers_model(self, mock_cls):
        instance = MagicMock()
        mock_cls.return_value = instance
        result = llmfactory.from_pretrained("tiny-gpt2")
        mock_cls.assert_called_once()
        instance.load.assert_called_once_with(None)
        assert result is instance

    @patch("sdevpy.llms.llmfactory.LlamaModel")
    def test_creates_llama_model(self, mock_cls):
        instance = MagicMock()
        mock_cls.return_value = instance
        result = llmfactory.from_pretrained("qwen3.5-0.8B")
        mock_cls.assert_called_once()
        instance.load.assert_called_once_with(None)
        assert result is instance

    @patch("sdevpy.llms.llmfactory.LlamaModel")
    def test_passes_max_context_tokens_to_load(self, mock_cls):
        instance = MagicMock()
        mock_cls.return_value = instance
        llmfactory.from_pretrained("qwen3.5-0.8B", max_context_tokens=8192)
        instance.load.assert_called_once_with(8192)

    @patch("sdevpy.llms.llmfactory.GptModel")
    def test_creates_gpt_model(self, mock_cls):
        instance = MagicMock()
        mock_cls.return_value = instance
        result = llmfactory.from_pretrained("gpt2-124M")
        assert mock_cls.call_args.args[0]['type'] == 'gpt'
        instance.load.assert_called_once_with(None)
        assert result is instance


class TestRunInstruction:
    def test_loads_responds_and_unloads(self):
        mock_model = MagicMock()
        mock_model.respond_instruction.return_value = "result"
        with patch("sdevpy.llms.llmfactory.from_pretrained", return_value=mock_model):
            response = llmfactory.run_instruction("tiny-gpt2", "sys", "usr")
        mock_model.respond_instruction.assert_called_once_with("sys", "usr")
        mock_model.unload.assert_called_once()
        assert response == "result"

    def test_unloads_even_on_exception(self):
        mock_model = MagicMock()
        mock_model.respond_instruction.side_effect = RuntimeError("boom")
        with patch("sdevpy.llms.llmfactory.from_pretrained", return_value=mock_model):
            with pytest.raises(RuntimeError):
                llmfactory.run_instruction("tiny-gpt2", "sys", "usr")
        mock_model.unload.assert_called_once()


#### transformers_model: decoding, generation arguments, pretty_print #############################

def _tensor_transformers(prompt_ids, generated_ids, decoded="answer"):
    """ Mock tokenizer/model around real tensors: generate returns prompt + new tokens, as HF does """
    m = TransformersModel({"repo_id": "x/y"})
    tok = MagicMock()
    tok.chat_template = "tmpl"
    tok.apply_chat_template.return_value = "formatted prompt"
    tok.return_value.to.return_value = {"input_ids": torch.tensor([prompt_ids]),
                                        "attention_mask": torch.ones(1, len(prompt_ids), dtype=torch.long)}
    tok.decode.return_value = decoded
    tok.eos_token_id = 99
    m.tokenizer = tok
    m.model = MagicMock()
    m.model.device = "cpu"
    m.model.generate.return_value = torch.tensor([prompt_ids + generated_ids])
    return m


@pytest.mark.parametrize("call", [lambda m: m.respond_prompt("hello"),
                                  lambda m: m.chat([{"role": "user", "content": "hello"}])])
def test_transformers_decodes_only_the_new_tokens(call):
    m = _tensor_transformers([5, 6, 7], [11, 12])
    call(m)
    (decoded_ids,), kwargs = m.tokenizer.decode.call_args
    assert decoded_ids.tolist() == [11, 12] and kwargs == {"skip_special_tokens": True}


@pytest.mark.parametrize("call", [lambda m: m.respond_prompt("hello"),
                                  lambda m: m.chat([{"role": "user", "content": "hello"}])])
def test_transformers_generate_arguments(call):
    """ Inputs moved to the model device and passed through, defaults, eos as pad token, no gradients """
    m = _tensor_transformers([5, 6], [11])
    grad_enabled = []

    def fake_generate(**kwargs):
        grad_enabled.append(torch.is_grad_enabled())
        return torch.tensor([[5, 6, 11]])

    m.model.generate.side_effect = fake_generate
    call(m)
    m.tokenizer.return_value.to.assert_called_once_with("cpu")
    kwargs = m.model.generate.call_args.kwargs
    assert kwargs["input_ids"].tolist() == [[5, 6]] and "attention_mask" in kwargs
    assert {k: kwargs[k] for k in ("max_new_tokens", "temperature", "num_beams", "do_sample", "top_p",
                                   "pad_token_id")} == {"max_new_tokens": 4096, "temperature": 0.2, "num_beams": 1,
                                                        "do_sample": True, "top_p": 0.9, "pad_token_id": 99}
    assert grad_enabled == [False]


def test_transformers_chat_kwargs_and_template():
    m = _tensor_transformers([5], [11])
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    m.chat(messages, max_tokens=64, temperature=0.0, num_beams=3, do_sample=False, top_p=1.0)
    m.tokenizer.apply_chat_template.assert_called_once_with(messages, tokenize=False, add_generation_prompt=True)
    m.tokenizer.assert_called_once_with("formatted prompt", return_tensors="pt")
    kwargs = m.model.generate.call_args.kwargs
    assert (kwargs["max_new_tokens"], kwargs["temperature"], kwargs["num_beams"], kwargs["do_sample"],
            kwargs["top_p"]) == (64, 0.0, 3, False, 1.0)


def test_transformers_chat_cleans_response():
    """ Thinking block and code fence stripped from the decoded text """
    m = _tensor_transformers([5], [11], decoded="<think>reasoning</think>\n```python\nx = 1\n```")
    assert m.chat([{"role": "user", "content": "hi"}]) == "x = 1"


def test_transformers_load_silences_and_restores_logger():
    logger = logging.getLogger("transformers.modeling_utils")
    logger.setLevel(logging.INFO)
    seen = []
    with patch("sdevpy.llms.transformers_model.AutoConfig"), \
         patch("sdevpy.llms.transformers_model.AutoTokenizer"), \
         patch("sdevpy.llms.transformers_model.AutoModelForCausalLM") as model_cls:
        model_cls.from_pretrained.side_effect = lambda *a, **k: seen.append(logger.level) or MagicMock()
        TransformersModel({"repo_id": "x/y"}).load()
        assert seen == [logging.ERROR] and logger.level == logging.INFO
        model_cls.from_pretrained.side_effect = OSError("no such repo")
        with pytest.raises(OSError, match="no such repo"):
            TransformersModel({"repo_id": "x/y"}).load()
    assert logger.level == logging.INFO  # restored on failure too
    logger.setLevel(logging.NOTSET)


def test_transformers_load_passes_config():
    with patch("sdevpy.llms.transformers_model.AutoConfig") as cfg_cls, \
         patch("sdevpy.llms.transformers_model.AutoTokenizer") as tok_cls, \
         patch("sdevpy.llms.transformers_model.AutoModelForCausalLM") as model_cls:
        m = TransformersModel({"repo_id": "org/model"})
        m.load()
        model_cls.from_pretrained.assert_called_once_with("org/model", config=cfg_cls.from_pretrained.return_value)
        assert m.model is model_cls.from_pretrained.return_value and m.tokenizer is tok_cls.from_pretrained.return_value
        assert m.underlying_model() is m.model


def test_transformers_pretty_print(capsys):
    """ Small real module: 10x5 linear (55 params, bias frozen) plus a 3-element buffer, float32 """
    net = torch.nn.Linear(10, 5)
    net.bias.requires_grad_(False)
    net.register_buffer("extra", torch.zeros(3))
    net.config = SimpleNamespace(name_or_path="org/tiny", model_type="tiny", architectures=["TinyForCausalLM"])
    net.device = torch.device("cpu")
    m = TransformersModel({"repo_id": "org/tiny"})
    m.model = net
    m.pretty_print()
    out = capsys.readouterr().out
    assert "Model name: org/tiny" in out and "Model type: tiny" in out
    assert "Architecture: ['TinyForCausalLM']" in out and "Running on: cpu" in out
    assert f"Number of parameters: {55 / 1e9:.3f}B" in out
    assert f"Number of trainable parameters: {50 / 1e9:.3f}B" in out
    assert f"Size(GB): {(55 + 3) * 4 / 1024 ** 3:.3f}" in out


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="unload() does 'del self.model' / 'del self.tokenizer' "
                   "instead of resetting them to None: afterwards underlying_model() and a second unload() raise "
                   "AttributeError")
def test_transformers_unload_resets_to_unloaded_state():
    m = TransformersModel({"repo_id": "x/y"})
    m.model, m.tokenizer = MagicMock(), MagicMock()
    m.unload()
    assert m.underlying_model() is None and m.tokenizer is None
    m.unload()  # idempotent

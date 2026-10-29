"""Token generators behind the Search-R1 agent loop: one interface, three engines.

The loop in `searchr1.py` (prompt, stop strings, <information> template, retrieval, answer extraction) is identical
whatever produces the tokens; only `generate(prompt) -> (new_text, hit_eos)` changes. Pick with `er rollout --engine`:

  transformers   Hugging Face generate() in-process. CUDA / MPS / CPU. Reference engine (slowest on a Mac).
  openai         Any OpenAI-compatible /v1/completions server: vllm-metal on a Mac (`scripts/serve_agent_vllm_metal.sh`),
                 vLLM on a CUDA box, or SGLang. Supports `--workers N` so N questions run concurrently
                 (continuous batching + prefix caching). Greedy output is then run-dependent: fix one
                 --max-num-seqs and one --workers per results table (docs/IDEAS.md, 29 Oct).
  mlx            mlx-lm in-process on Apple Silicon (`uv sync --extra mac`; model folder from
                 `scripts/convert_agent_mlx.sh`). Single stream; about 3x faster than transformers on MPS.

All three run the same bf16 weights with greedy decoding. They are not bit-identical: bf16 accumulation order
differs by kernel and greedy argmax amplifies last-bit ties, so sub-queries can diverge on some questions while EM
agreement stays high (docs/SPEED_ON_MAC.md). One engine per table.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass

STOPS_DEFAULT = ("</search>", "</answer>")


@dataclass
class GenConfig:
    max_new_tokens: int = 512
    temperature: float = 0.0
    seed: int = 0
    stops: tuple[str, ...] = STOPS_DEFAULT


class Generator:
    """generate(prompt_text) -> (new_text, hit_eos). `hit_eos` means the model emitted its end-of-turn token
    (not merely a stop string); the loop treats a `</answer>` in the text as the end as well."""
    name = "base"
    supports_concurrency = False

    def generate(self, prompt: str) -> tuple[str, bool]:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict:
        return {"engine": self.name}


class TransformersGenerator(Generator):
    name = "transformers"

    def __init__(self, model_id: str, device, dtype, cfg: GenConfig, tok=None):
        import torch
        import transformers

        from .searchr1 import STOP_SEQS, StopOnSequence  # noqa: F401 (circular-safe: imported at call time)
        self.torch, self.cfg, self.device = torch, cfg, device
        self.tok = tok or transformers.AutoTokenizer.from_pretrained(model_id)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.eos = [151645, 151643]  # Qwen2.5 <|im_end|>, <|endoftext|>
        self.stop = transformers.StoppingCriteriaList([StopOnSequence(STOP_SEQS, self.tok)])
        self.model_id = model_id

    def generate(self, prompt: str) -> tuple[str, bool]:
        torch = self.torch
        with torch.no_grad():
            ids = self.tok.encode(prompt, return_tensors="pt").to(self.device)
            kw = dict(max_new_tokens=self.cfg.max_new_tokens, stopping_criteria=self.stop, pad_token_id=self.tok.eos_token_id)
            if self.cfg.temperature > 0:
                torch.manual_seed(self.cfg.seed)
                kw.update(do_sample=True, temperature=self.cfg.temperature)
            else:
                kw.update(do_sample=False)
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), **kw)
            new = out[0][ids.shape[1]:]
            return self.tok.decode(new, skip_special_tokens=True), out[0][-1].item() in self.eos

    def describe(self) -> dict:
        return {"engine": self.name, "engine_model": self.model_id, "device": str(self.device)}


class OpenAIServerGenerator(Generator):
    """/v1/completions with the *raw prompt string* (the chat template is already applied by the loop), the loop's
    stop strings, and include_stop_str_in_output so the returned text ends with `</search>` exactly like the
    in-process engines. Verified against Transformers tokenization on vllm-metal (scripts/bench/stoptest_vllm_metal.sh)."""
    name = "openai"
    supports_concurrency = True

    def __init__(self, url: str, model: str, cfg: GenConfig, timeout: int = 900):
        import requests
        self.requests, self.cfg, self.timeout = requests, cfg, timeout
        self.url = url.rstrip("/")
        if not self.url.endswith("/v1/completions"):
            self.url = self.url.rsplit("/v1", 1)[0] + "/v1/completions"
        self.extra = {}
        if os.environ.get("ER_OPENAI_API_KEY"):
            self.extra["headers"] = {"Authorization": f"Bearer {os.environ['ER_OPENAI_API_KEY']}"}
        self._session = threading.local()
        self.model = model or self._first_model()

    def _first_model(self) -> str:
        r = self.requests.get(self.url.rsplit("/v1", 1)[0] + "/v1/models", timeout=30, **self.extra).json()
        return r["data"][0]["id"]

    def _sess(self):
        s = getattr(self._session, "s", None)
        if s is None:
            s = self._session.s = self.requests.Session()
        return s

    def generate(self, prompt: str) -> tuple[str, bool]:
        body = {"model": self.model, "prompt": prompt, "max_tokens": self.cfg.max_new_tokens,
                "temperature": self.cfg.temperature, "stop": list(self.cfg.stops), "include_stop_str_in_output": True,
                "skip_special_tokens": True}
        if self.cfg.temperature > 0:
            body["seed"] = self.cfg.seed
        r = self._sess().post(self.url, json=body, timeout=self.timeout, **self.extra)
        if r.status_code == 400 and ("context length" in r.text or "too long" in r.text or "maximum" in r.text):
            # prompt longer than the server's --max-model-len: Transformers has no such cap, so serve with a limit
            # above the loop's worst case (scripts/serve_agent_vllm_metal.sh uses 8192). Recorded as a max_tokens stop.
            self.n_context_errors = getattr(self, "n_context_errors", 0) + 1
            print(f"[engine] 400 from server (context length); prompt ~{len(prompt) // 4} tokens — raise --max-model-len", flush=True)
            return "", False
        r.raise_for_status()
        c = r.json()["choices"][0]
        text = c["text"]
        stopped_on_string = any(text.rstrip().endswith(s) for s in self.cfg.stops)
        # finish_reason is "stop" for both an EOS token and a stop string; only the former is a real end of turn
        return text, c.get("finish_reason") == "stop" and not stopped_on_string

    def describe(self) -> dict:
        return {"engine": self.name, "engine_url": self.url, "engine_model": self.model}


class MLXGenerator(Generator):
    name = "mlx"

    def __init__(self, model_path: str, cfg: GenConfig):
        try:
            from mlx_lm import load, stream_generate
            from mlx_lm.sample_utils import make_sampler
        except ImportError as e:  # pragma: no cover
            raise SystemExit("mlx-lm is not installed: `uv sync --extra mac` (Apple Silicon only)") from e
        self.model_path, self.cfg = model_path, cfg
        self.model, self.tok = load(model_path)
        self.stream_generate = stream_generate
        self.sampler = make_sampler(temp=cfg.temperature)
        if cfg.temperature > 0:
            import mlx.core as mx
            mx.random.seed(cfg.seed)

    def generate(self, prompt: str) -> tuple[str, bool]:
        text, eos = "", False
        for r in self.stream_generate(self.model, self.tok, prompt=prompt, max_tokens=self.cfg.max_new_tokens,
                                      sampler=self.sampler):
            text += r.text
            if r.finish_reason == "stop":
                eos = True
            if any(s in text for s in self.cfg.stops):
                break
        return text, eos

    def describe(self) -> dict:
        return {"engine": self.name, "engine_model": self.model_path}


def make_generator(engine: str, model_id: str, cfg: GenConfig, device=None, dtype=None, tok=None,
                   server_url: str = "", server_model: str = "", model_path: str = "") -> Generator:
    if engine == "transformers":
        return TransformersGenerator(model_id, device, dtype, cfg, tok=tok)
    if engine == "openai":
        return OpenAIServerGenerator(server_url or os.environ.get("ER_SERVER_URL", "http://localhost:8011"),
                                     server_model, cfg)
    if engine == "mlx":
        from ..paths import ROOT
        return MLXGenerator(model_path or os.environ.get("ER_MLX_MODEL", str(ROOT / "models" / "searchr1-3b-it-bf16-mlx")), cfg)
    raise ValueError(f"unknown engine {engine!r} (transformers | openai | mlx)")

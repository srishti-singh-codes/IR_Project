"""Dense query/passage encoders for every retriever in Table 1(a), device-agnostic (CUDA / MPS / CPU).

Registry keys (use with --retriever):
  e5            intfloat/e5-base-v2           mean pooling, "query: " / "passage: " prefixes     (baseline)
  agentic-r     liuwenhan/Agentic-R_e5        E5 fine-tune; query = "query: <Q> [SEP] <sub-query>" (Agentic-R [7])
  critic-embed  zarif98sjs/Critic-Embed       stella_en_400M_v5 fine-tune; s2p_query prompt      (Critic-R [1])
  agentir       Tevatron/AgentIR-4B           Qwen3-based, last-token pooling, reasoning+query   (Phase 2 only)
  qwen3-0.6b    Qwen/Qwen3-Embedding-0.6B     untuned instruction-following embedder, last-token pooling (extended research)
A query that already starts with "Instruct: " brings its own instruction and is not given the default prefix.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from ..device import empty_cache, get_device, get_dtype


@dataclass
class EncoderSpec:
    hf_id: str
    pooling: str            # mean | cls | last
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 256
    passage_max_length: int | None = None    # when passages are cut shorter than queries (ITER: 512)
    normalize: bool = True
    trust_remote_code: bool = False
    sentence_transformer_prompt: str | None = None   # for stella-style prompt_name models
    projection: str | None = None                    # "<hf_repo>:<subdir>" holding a sentence-transformers Dense layer


REGISTRY: dict[str, EncoderSpec] = {
    "e5": EncoderSpec("intfloat/e5-base-v2", "mean", "query: ", "passage: ", 256),
    "agentic-r": EncoderSpec("liuwenhan/Agentic-R_e5", "mean", "query: ", "passage: ", 256),
    # Follows Critic-R's inference server (search-r1/search/retrieval_server__stella400M.py): "Instruct: ...\nQuery: "
    # prefix, masked mean pooling, then stella's 2_Dense_768 projection (taken from the base model), max_length 256.
    "critic-embed": EncoderSpec("zarif98sjs/Critic-Embed", "mean",
                                "Instruct: Given a query, retrieve relevant passages that answer the query.\nQuery: ",
                                "", 256, trust_remote_code=True, projection="NovaSearch/stella_en_400M_v5:2_Dense_768"),
    # ---- released agent-trajectory retrievers (Phase 2 reference rows; no training needed) ----
    # LRAT [14]: e5 variant uses mean pooling, Qwen3 variant uses last-token ("eos"); prefix from LRAT/searcher.
    "lrat-e5": EncoderSpec("Yuqi-Zhou/LRAT-multilingual-e5-large", "mean",
                           "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                           "", 512),
    "lrat-qwen3": EncoderSpec("Yuqi-Zhou/LRAT-Qwen3-Embedding-0.6B", "last",
                              "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                              "", 512),
    # ITER [2]: Qwen3-Embedding fine-tunes, last-token pooling, passages cut at 512 tokens, trained and served in bf16.
    # The prefix here is the generic one (ITER's "i0"), for inputs every retriever gets.  The input the checkpoints
    # were trained on ("i7": question, reasoning, sub-query, earlier sub-queries, with its own instruction) is built
    # by history/replay.py, iter_query(); the reference is ITER/src/memory_utils.py, build_redesign_query().
    "iter-0.6b": EncoderSpec("ielabgroup/ITER-Qwen3-Embedding-0.6B", "last",
                             "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                             "", 2048, passage_max_length=512),
    "iter-4b": EncoderSpec("ielabgroup/ITER-Qwen3-Embedding-4B", "last",
                           "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                           "", 2048, passage_max_length=512),
    # The untuned backbone family of LRAT / ITER / AgentIR, smallest size.  Format of its model card:
    # 'Instruct: {task}\nQuery:{query}' (no space after "Query:"), documents without instruction, last-token pooling
    # with left padding, L2-normalised; the tokenizer appends the end-of-text token itself.
    "qwen3-0.6b": EncoderSpec("Qwen/Qwen3-Embedding-0.6B", "last",
                              "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                              "", 512),
    "agentir": EncoderSpec(
        "Tevatron/AgentIR-4B", "last",
        "Instruct: Given a user's reasoning followed by a web search query, retrieve relevant passages that "
        "answer the query while incorporating the user's reasoning\nQuery:", "", 8192),
}


class DenseEncoder:
    def __init__(self, name: str, device=None, dtype: str = "auto", batch_size: int = 64):
        self.name = name
        self.spec = REGISTRY[name]
        self.device = device or get_device()
        self.dtype = get_dtype(self.device, dtype)
        # 16 GB unified memory: bs64 stalled on MPS where bs32 runs at ~1.3-2.5s/batch (M1 Pro).
        self.batch_size = min(batch_size, 32) if self.device.type == "mps" else batch_size
        # MPS builds a kernel graph per input shape; length-sorted batches give ~every batch a new length, and a long
        # run slows to a crawl. Rounding lengths up to a multiple of 64 caps it at max_length/64 shapes.
        self.pad_multiple = 64 if self.device.type == "mps" else None
        if self.spec.pooling == "st":
            # sentence-transformers handles stella's custom prompts / remote code.
            from sentence_transformers import SentenceTransformer
            kwargs = {"trust_remote_code": True}
            if self.device.type != "cuda":
                # stella's NewModel defaults to xformers memory-efficient attention (CUDA only).
                kwargs["config_kwargs"] = {"use_memory_efficient_attention": False, "unpad_inputs": False}
            self.st = SentenceTransformer(self.spec.hf_id, device=str(self.device), **kwargs)
            self.st.max_seq_length = self.spec.max_length
        else:
            self.tok = AutoTokenizer.from_pretrained(self.spec.hf_id, trust_remote_code=self.spec.trust_remote_code,
                                                     padding_side="left" if self.spec.pooling == "last" else "right")
            kw = {}
            try:
                import xformers  # noqa: F401
                has_xformers = self.device.type == "cuda"
            except ImportError:
                has_xformers = False
            if self.spec.trust_remote_code and not has_xformers:
                # stella's NewModel defaults to xformers memory-efficient attention + unpadding; without xformers
                # (every Mac, and CUDA boxes that did not install it) fall back to its SDPA attention class below.
                kw.update(use_memory_efficient_attention=False, unpad_inputs=False)
                if self.device.type == "mps" and dtype == "auto":
                    # M1/M2 have no native bf16 (MPS emulates it); fp16 is ~1.5x faster for this encoder.
                    self.dtype = torch.float16
            self.model = AutoModel.from_pretrained(self.spec.hf_id, dtype=self.dtype,
                                                   trust_remote_code=self.spec.trust_remote_code, **kw).to(self.device).eval()
            if self.spec.trust_remote_code and not has_xformers:
                # Its fallback eager attention is ~120x slower than SDPA on MPS (302s vs 2.5s per 32x256 batch, M1 Pro),
                # and from_pretrained refuses attn_implementation="sdpa". Swap in the model's own SDPA class:
                # same weights, only _attention differs.
                sdpa = getattr(sys.modules[type(self.model).__module__], "NewSdpaAttention", None)
                if sdpa is not None:
                    for layer in self.model.encoder.layer:
                        layer.attention.__class__ = sdpa
            self.proj = None
            if self.spec.projection:
                from huggingface_hub import hf_hub_download
                repo, sub = self.spec.projection.split(":")
                sd = torch.load(hf_hub_download(repo, f"{sub}/pytorch_model.bin"), map_location="cpu", weights_only=True)
                sd = {k.replace("linear.", ""): v for k, v in sd.items()}
                self.proj = torch.nn.Linear(sd["weight"].shape[1], sd["weight"].shape[0])
                self.proj.load_state_dict(sd)
                self.proj = self.proj.to(self.device, self.dtype).eval()

    # ----- text formatting ------------------------------------------------------------------
    def format_query(self, sub_query: str, question: str | None = None, reasoning: str | None = None,
                     past_queries: list[str] | None = None) -> str:
        """Retriever-input conditions of Table 1(c). Each released retriever has its own native format."""
        if self.name == "agentic-r":
            return f"{question} [SEP] {sub_query}" if question else sub_query
        if self.name == "agentir":
            return f"Reasoning: {reasoning or ''}\n\nQuery: {sub_query}\n"
        parts = []
        if past_queries:
            parts.append(" ".join(past_queries))
        if reasoning:
            parts.append(reasoning)
        parts.append(sub_query)
        return " ".join(p for p in parts if p)

    # ----- encoding ---------------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        if self.spec.pooling == "st":
            kw = {"prompt_name": self.spec.sentence_transformer_prompt} if is_query else {}
            return self.st.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.spec.normalize,
                                  convert_to_numpy=True, show_progress_bar=len(texts) > 1000, **kw).astype(np.float32)
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        # Longest-first so each batch pads to similar lengths (and an OOM shows up on the first batch, not the last).
        order = sorted(range(len(texts)), key=lambda j: -len(texts[j]))
        texts = [texts[j] for j in order]
        out = []
        rng = range(0, len(texts), self.batch_size)
        for n, i in enumerate(tqdm(rng, desc=f"encode[{self.name}]", disable=len(texts) < 1000)):
            if n and n % 50 == 0:
                empty_cache(self.device)  # MPS allocator fragments on varying shapes and slows down over a long run
            batch = self.tok([t if (is_query and t.startswith("Instruct: ")) else prefix + t for t in texts[i:i + self.batch_size]],
                             padding=True, truncation=True,
                             max_length=self.spec.max_length if is_query else (self.spec.passage_max_length or self.spec.max_length),
                             return_tensors="pt",
                             pad_to_multiple_of=self.pad_multiple).to(self.device)
            h = self.model(**batch, return_dict=True).last_hidden_state
            if self.spec.pooling == "mean":
                m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            elif self.spec.pooling == "cls":
                v = h[:, 0]
            else:  # last token (left padded)
                v = h[:, -1]
            if self.proj is not None:
                v = self.proj(v)
            if self.spec.normalize:
                v = F.normalize(v, p=2, dim=-1)
            out.append(v.float().cpu().numpy())
        emb = np.concatenate(out, 0)
        res = np.empty_like(emb)
        res[order] = emb
        return res

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, is_query=True)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, is_query=False)

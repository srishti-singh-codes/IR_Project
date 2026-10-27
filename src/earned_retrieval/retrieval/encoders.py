"""Dense query/passage encoders for every retriever in Table 1(a), device-agnostic (CUDA / MPS / CPU).

Registry keys (use with --retriever):
  e5            intfloat/e5-base-v2           mean pooling, "query: " / "passage: " prefixes     (baseline)
  agentic-r     liuwenhan/Agentic-R_e5        E5 fine-tune; query = "query: <Q> [SEP] <sub-query>" (Agentic-R [7])
  critic-embed  zarif98sjs/Critic-Embed       stella_en_400M_v5 fine-tune; s2p_query prompt      (Critic-R [1])
  agentir       Tevatron/AgentIR-4B           Qwen3-based, last-token pooling, reasoning+query   (Phase 2 only)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from ..device import get_device, get_dtype


@dataclass
class EncoderSpec:
    hf_id: str
    pooling: str            # mean | cls | last
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 256
    normalize: bool = True
    trust_remote_code: bool = False
    sentence_transformer_prompt: str | None = None   # for stella-style prompt_name models


REGISTRY: dict[str, EncoderSpec] = {
    "e5": EncoderSpec("intfloat/e5-base-v2", "mean", "query: ", "passage: ", 256),
    "agentic-r": EncoderSpec("liuwenhan/Agentic-R_e5", "mean", "query: ", "passage: ", 256),
    "critic-embed": EncoderSpec("zarif98sjs/Critic-Embed", "st", "", "", 512, trust_remote_code=True,
                                sentence_transformer_prompt="s2p_query"),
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
        self.batch_size = batch_size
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
            self.model = AutoModel.from_pretrained(self.spec.hf_id, torch_dtype=self.dtype,
                                                   trust_remote_code=self.spec.trust_remote_code).to(self.device).eval()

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
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = self.tok([prefix + t for t in texts[i:i + self.batch_size]], padding=True, truncation=True,
                             max_length=self.spec.max_length, return_tensors="pt").to(self.device)
            h = self.model(**batch, return_dict=True).last_hidden_state
            if self.spec.pooling == "mean":
                m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            elif self.spec.pooling == "cls":
                v = h[:, 0]
            else:  # last token (left padded)
                v = h[:, -1]
            if self.spec.normalize:
                v = F.normalize(v, p=2, dim=-1)
            out.append(v.float().cpu().numpy())
        return np.concatenate(out, 0)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, is_query=True)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, is_query=False)

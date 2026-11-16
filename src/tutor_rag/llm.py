"""Chat model wrappers. Everything downstream only needs `generate(conversations) -> List[str]`.

  HFChatLLM         local Hugging Face model (Qwen3-4B by default) for the tutor; batched; thinking mode off
  AnthropicChatLLM  optional API model for the LLM judge or a reference baseline
  ScriptedLLM       canned replies for tests and dry runs (no GPU)
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional

from . import config, prompts

Message = Dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}
_THINK = re.compile(r"<think>.*?</think>", re.S)


class ChatLLM:
    name = "base"

    def generate(self, conversations: List[List[Message]], max_new_tokens: int = 256,
                 temperature: float = 0.0) -> List[str]:
        raise NotImplementedError

    def chat(self, messages: List[Message], **kw) -> str:
        return self.generate([messages], **kw)[0]


class HFChatLLM(ChatLLM):
    """Local Qwen3: CUDA fp16, then MPS/CPU fp32; optional CUDA-only 4-bit loading."""

    def __init__(self, model_id: Optional[str] = None, load_in_4bit: bool = False,
                 batch_size: int = 8, enable_thinking: bool = False,
                 offline: bool = config.OFFLINE,
                 adapter_path: Optional[str] = None):
        model_id = config.resolve_resource(model_id or config.LOCAL_MODEL_PATH or config.TUTOR_MODEL,
                                           "model", offline)
        if adapter_path is not None:
            adapter_path = config.validate_local_resource(adapter_path, "adapter")
            config.validate_adapter_base(adapter_path, model_id)
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError("Loading a LoRA adapter requires the optional peft package; "
                                  "use adapter_path=None for the base model.") from exc
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = config.select_device(torch)
        if load_in_4bit and self.device != "cuda":
            raise ValueError("4-bit loading requires CUDA; use ordinary loading on MPS/CPU")
        self.name = model_id + (f"+adapter:{adapter_path}" if adapter_path else "")
        self.adapter_path = adapter_path
        self.batch_size = batch_size
        self.enable_thinking = enable_thinking
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left",
                                                local_files_only=offline, trust_remote_code=False)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": {"": "cuda:0" if self.device == "cuda" else self.device}, "local_files_only": offline,
              "trust_remote_code": False, "use_safetensors": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        if adapter_path is not None:
            self.model = PeftModel.from_pretrained(self.model, adapter_path,
                                                  local_files_only=True, is_trainable=False).eval()
        self._torch = torch

    def _render(self, msgs: List[Message]) -> str:
        return prompts.render_chat_text(self.tok, msgs, enable_thinking=self.enable_thinking)

    def generate(self, conversations, max_new_tokens=256, temperature=0.0):
        outs: List[str] = []
        self.last_raw_outputs = []
        for i in range(0, len(conversations), self.batch_size):
            prompts = [self._render(m) for m in conversations[i:i + self.batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
            if temperature > 0:
                gen_kw.update(do_sample=True, temperature=temperature, top_p=0.8)
            else:
                gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with self._torch.no_grad():
                ids = self.model.generate(**enc, **gen_kw)
            for row in ids[:, enc["input_ids"].shape[1]:]:
                decoded = self.tok.decode(row, skip_special_tokens=True)
                self.last_raw_outputs.append(decoded)
                outs.append(_THINK.sub("", decoded).strip())
        return outs


class AnthropicChatLLM(ChatLLM):
    """Claude via the Anthropic SDK. Reads credentials from ANTHROPIC_API_KEY (or an `ant auth login` profile).

    Uses the server-side refusal fallback so a rare safety-classifier refusal is retried on
    another model instead of failing the run.
    """

    def __init__(self, model: str = config.JUDGE_MODEL, offline: bool = config.OFFLINE):
        if offline:
            raise ValueError("Anthropic API is disabled in strict offline mode. "
                             "Use scripted/HF with local resources, or explicitly set offline=False.")
        import anthropic

        self.client = anthropic.Anthropic()
        self.name = model

    def generate(self, conversations, max_new_tokens=1024, temperature=0.0):
        outs = []
        for msgs in conversations:
            system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
            rest = [m for m in msgs if m["role"] != "system"]
            kw = {"system": system} if system else {}
            resp = self.client.beta.messages.create(
                model=self.name,
                max_tokens=max(max_new_tokens, 1024),
                messages=rest,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **kw,
            )
            if resp.stop_reason == "refusal":
                outs.append("")
                continue
            outs.append("".join(b.text for b in resp.content if b.type == "text").strip())
        return outs


class ScriptedLLM(ChatLLM):
    """Returns `fn(messages)` for each conversation. For tests and pipeline dry runs."""

    name = "scripted"

    def __init__(self, fn: Optional[Callable[[List[Message]], str]] = None):
        self.fn = fn or (lambda msgs: "A")

    def generate(self, conversations, max_new_tokens=256, temperature=0.0):
        return [self.fn(m) for m in conversations]


def build_llm(backend: str, **kw) -> ChatLLM:
    if backend == "hf":
        return HFChatLLM(**kw)
    if backend == "anthropic":
        return AnthropicChatLLM(**kw)
    if backend == "scripted":
        return ScriptedLLM()
    raise ValueError(f"unknown backend {backend!r}")

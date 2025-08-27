# llm/clients.py
import os, yaml, json
from pathlib import Path
from typing import Dict, Any

CFG_PATH = Path(__file__).parent / "config.yaml"

def load_llm_config(path: Path = CFG_PATH) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    # 环境变量覆盖
    provs = ["GPT","VLM","QWEN","QWEN3","KIMI","DEEPSEEK","CLAUDE","GENERIC"]
    for p in provs:
        env_base = os.getenv(f"{p}_API_BASE")
        env_key  = os.getenv(f"{p}_API_KEY")
        env_model= os.getenv(f"{p}_MODEL")
        if env_base: data["api_base"][p] = env_base
        if env_key:  data["api_key"][p]  = env_key
        if env_model:data["model"][p]    = env_model
    # 兼容通用 OPENAI_*
    if os.getenv("OPENAI_API_KEY"):
        data["api_key"]["GPT"] = os.getenv("OPENAI_API_KEY")
    if os.getenv("OPENAI_API_BASE"):
        data["api_base"]["GPT"] = os.getenv("OPENAI_API_BASE")
    if os.getenv("OPENAI_MODEL"):
        data["model"]["GPT"] = os.getenv("OPENAI_MODEL")
    return data

class LLMClient:
    """
    统一 Chat Completions 接口的轻量封装。
    - 对 GPT/QWEN/GENERIC 使用 OpenAI 兼容接口
    - 对 CLAUDE 使用 Anthropic 官方接口（messages）
    """
    def __init__(self, provider: str, api_base: str, api_key: str, model: str):
        self.provider = provider.upper()
        self.api_base = api_base
        self.api_key  = api_key
        self.model    = model

        if self.provider in ("GPT","VLM","QWEN","QWEN3","KIMI","DEEPSEEK","GENERIC"):
            try:
                from openai import OpenAI
            except Exception as e:
                raise RuntimeError("请 `pip install openai`") from e
            self._kind = "openai_compat"
            self._cli  = OpenAI(base_url=self.api_base, api_key=self.api_key)
        elif self.provider == "CLAUDE":
            try:
                import anthropic
            except Exception as e:
                raise RuntimeError("请 `pip install anthropic`") from e
            self._kind = "anthropic"
            self._cli  = anthropic.Anthropic(api_key=self.api_key)
        else:
            raise ValueError(f"未知 provider: {self.provider}")

    def chat(self, messages, temperature=0.2, max_tokens=2048) -> str:
        if self._kind == "openai_compat":
            resp = self._cli.chat.completions.create(
                model=self.model, messages=messages,
                temperature=temperature
            )
            return resp.choices[0].message.content
        else:  # CLAUDE
            # messages: [{"role":"user","content": "..."} , ...]
            # 拼 system+user
            system = ""
            parts = []
            for m in messages:
                if m["role"] == "system":
                    system += m["content"] + "\n"
                elif m["role"] == "user":
                    parts.append({"type":"text","text": m["content"]})
                elif m["role"] == "assistant":
                    parts.append({"type":"text","text": m["content"]})
            resp = self._cli.messages.create(
                model=self.model,
                system=system or None,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role":"user","content": parts}]
            )
            return resp.content[0].text

def get_client(cfg: dict = None) -> LLMClient:
    cfg = cfg or load_llm_config()
    p = cfg["provider"].upper()
    return LLMClient(
        provider=p,
        api_base=cfg["api_base"][p],
        api_key =cfg["api_key"][p],
        model   =cfg["model"][p],
    )

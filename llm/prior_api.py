# llm/prior_codegen_api.py
# 自然语言 → prior_policy 代码 → 写入 llm_hooks.py，并提供热加载
import re, ast, importlib.util, importlib, textwrap
from pathlib import Path
from typing import Callable
from .clients import get_client, load_llm_config

# New import for text templating
import string

ROOT = Path(__file__).parent
HOOKS_PATH = ROOT / "llm_hooks.py"

_SYS = """你是控制策略工程师。请生成一个*确定性的*先验策略函数。
函数签名:
    def prior_policy(obs_array: np.ndarray) -> np.ndarray
约束：
- 只用 numpy；不要随机数/外部依赖。
- obs_array (N,D)；每行可为 dict，含: self_pos(2,), self_vel(2,),
  neighbors_pos(K,2), neighbors_vel(K,2), targets_pos(M,2), comm_R(float), safety_d(float)。
- 组合四项：目标吸引(最近/未覆盖)；碰撞斥力(1/d^2，阈值 near*safety_d)；
  速度同步(-k*Δv)；连通保持(最近邻>0.9*comm_R 时靠近)。
- 顶部放 PARAMS 字典；数值稳定(加 eps)；最后 clip 到 [-1,1]。
- 只输出单个 ```python 代码块（含 import 与完整函数体）。
"""

_USER_TMPL = """[任务说明]
{zh_text}

请直接输出代码块。
"""

# Template from direction.md section 1
_PRIOR_POLICY_TMPL = string.Template('''
任务：多机无人机编队在 $region 中移动，需尽量覆盖目标，同时保持连通并避免碰撞。
你将编写一个**先验策略函数** `prior_policy(obs_array)->actions`。
**观测格式**：`obs[i]` 包含 $fields。
**动作空间**：每个智能体输出二维加速度 `a∈[-1,1]^2`。
**基本原则**：

1. **吸引**：朝最近/权重最高的未覆盖目标移动；
2. **斥力**：与最近邻保持距离 ≥ `safety_d`；
3. **同步**：与邻居速度对齐（少振荡）；
4. **连通**：距最近邻超过 `0.9*comm_R` 时优先靠近；
5. **数值稳定**：所有向量归一化，系数上限 $k_max，动作裁剪到 `[-1,1]`。
   **输出**：返回 `(N,2)` 的 `np.ndarray`，与 `obs_array` 一一对应。
   只用**给定 API**，不要引入随机性或外部依赖；写清楚每一步的注释。
''')

def _extract(code_text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", code_text, re.S | re.I)
    return m.group(1).strip() if m else code_text.strip()

def _check(src: str):
    tree = ast.parse(src)
    ok = False
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "prior_policy":
            if n.args.args and n.args.args[0].arg == "obs_array":
                ok = True
    if not ok:
        raise RuntimeError("生成代码缺少 prior_policy(obs_array)。")

def _write_hooks(code: str):
    header = "# llm_hooks.py - 由 prior_codegen_api 生成/覆盖 prior_policy\n"
    if HOOKS_PATH.exists():
        base = HOOKS_PATH.read_text(encoding="utf-8")
        pattern = r"(?s)\ndef\s+prior_policy\s*\(.*?\)\s*->.*?:.*?return\s+.*?\n"
        new_src = re.sub(pattern, "\n"+code+"\n", base)
        if new_src == base:
            new_src = base.rstrip()+"\n\n"+code+"\n"
        HOOKS_PATH.write_text(new_src, encoding="utf-8")
    else:
        HOOKS_PATH.write_text(header + "\n" + code + "\n", encoding="utf-8")

def generate_prior_from_text(zh_text: str, temperature=0.2) -> str:
    cli = get_client()
    content = cli.chat(
        messages=[
            {"role":"system","content": _SYS},
            {"role":"user","content": _USER_TMPL.format(zh_text=zh_text)}
        ],
        temperature=temperature
    )
    code = _extract(content)
    _check(code)
    _write_hooks(code)
    return str(HOOKS_PATH)

def generate_prior_policy(region: str, fields: str, k_max: float = 1.0, temperature: float = 0.2) -> str:
    """Generate prior_policy using direction.md template 1"""
    zh_text = _PRIOR_POLICY_TMPL.substitute(region=region, fields=fields, k_max=k_max)
    return generate_prior_from_text(zh_text, temperature)

def load_prior_policy() -> Callable:
    if not HOOKS_PATH.exists():
        # fallback
        import numpy as np
        def _fallback(obs_array: np.ndarray) -> np.ndarray:
            return np.zeros((len(obs_array),2), dtype=np.float32)
        return _fallback

    spec = importlib.util.spec_from_file_location("llm_hooks", HOOKS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    return getattr(mod, "prior_policy")

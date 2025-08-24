# llm/basic_api.py
# 统一的基础 API 封装：从 state / obs_row 提供规范函数
# 依赖：numpy；与项目 env.get_state() / obs 的字段约定保持一致

from __future__ import annotations
from typing import List, Tuple, Dict, Iterable, Optional
import numpy as np
import string
import json # Added for constraint parsing

# ----------------------------- 工具函数 -----------------------------

def _as_np(x, dtype=np.float32):
    return np.asarray(x, dtype=dtype)

def _pairwise_d2(P: np.ndarray) -> np.ndarray:
    """(n,2) -> (n,n) 平方距离"""
    return ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)

def _neighbors_by_range(positions: np.ndarray,
                        agent_id: int,
                        comm_R: float) -> List[int]:
    """按通信半径在全局 positions 里找邻居"""
    P = _as_np(positions)
    d2 = _pairwise_d2(P)
    nbh = np.where((d2[agent_id] <= comm_R * comm_R) & (np.arange(len(P)) != agent_id))[0]
    return nbh.astype(int).tolist()

def _obs_row_is_dict(obs_row) -> bool:
    return isinstance(obs_row, dict) or hasattr(obs_row, "keys")

# ----------------------------- 基础 API -----------------------------

def get_active_agents(state: Dict) -> List[int]:
    """返回活跃智能体 ID 列表"""
    aa = state.get("active_agents", None)
    if aa is None:
        return list(range(len(state.get("positions", []))))
    return list(int(i) for i in aa)

def get_self_position(obs_row: Dict, fallback_state: Optional[Dict] = None, agent_id: Optional[int] = None) -> np.ndarray:
    """
    返回 agent 的位置 (2,)
    - 优先从 obs_row['self_pos'] 读取；
    - 若没有且提供了 fallback_state + agent_id，则用全局 positions[agent_id]
    """
    if _obs_row_is_dict(obs_row) and ("self_pos" in obs_row):
        return _as_np(obs_row["self_pos"])
    if fallback_state is not None and agent_id is not None:
        return _as_np(fallback_state["positions"][agent_id])
    return np.zeros(2, dtype=np.float32)

def get_self_velocity(obs_row: Dict, fallback_state: Optional[Dict] = None, agent_id: Optional[int] = None) -> np.ndarray:
    """返回 agent 的速度 (2,)"""
    if _obs_row_is_dict(obs_row) and ("self_vel" in obs_row):
        return _as_np(obs_row["self_vel"])
    if fallback_state is not None and agent_id is not None:
        return _as_np(fallback_state["velocities"][agent_id])
    return np.zeros(2, dtype=np.float32)

def get_targets_position(state: Dict) -> np.ndarray:
    """返回目标坐标 (M,2)，可能为 (0,2)"""
    T = state.get("targets", [])
    if T is None:
        return np.zeros((0, 2), dtype=np.float32)
    return _as_np(T)

def get_communication_range(state_or_obs: Dict) -> float:
    """通信半径"""
    return float(state_or_obs.get("communication_range", 1.0))

def get_coverage_radius(state_or_obs: Dict) -> float:
    """覆盖半径（可标量或按 agent）——此处统一返回标量"""
    cov = state_or_obs.get("coverage_radius", 0.5)
    if isinstance(cov, (list, tuple, np.ndarray)):
        cov = np.asarray(cov, dtype=np.float32).reshape(-1)
        return float(cov[0])
    return float(cov)

def get_safety_distance(state_or_obs: Dict) -> float:
    return float(state_or_obs.get("safety_distance", 0.1))

def get_neighbor_id_list(agent_id: int,
                         state: Dict,
                         obs_row: Optional[Dict] = None) -> List[int]:
    """
    返回邻居 ID 列表。
    - 若 obs_row 提供了 neighbors_ids / neighbors_pos，则优先使用；
    - 否则基于全局 positions + communication_range 计算。
    """
    if obs_row is not None and _obs_row_is_dict(obs_row):
        if "neighbors_ids" in obs_row:
            return list(int(i) for i in obs_row["neighbors_ids"])
        # 有些 obs 直接给 neighbors_pos，但没有 id；尝试回推 id
        if "neighbors_pos" in obs_row and "positions" in state:
            npos = _as_np(obs_row["neighbors_pos"])
            P = _as_np(state["positions"])
            # 按位置近似匹配（可能有重复/误差）
            ids = []
            for p in npos:
                j = int(np.argmin(((P - p) ** 2).sum(-1)))
                if j != agent_id:
                    ids.append(j)
            return ids

    # 回退：全局按通信半径计算
    return _neighbors_by_range(state["positions"], agent_id, get_communication_range(state))

def get_neighbor_positions(agent_id: int,
                           state: Dict,
                           obs_row: Optional[Dict] = None) -> np.ndarray:
    """返回邻居位置 (K,2)"""
    if obs_row is not None and _obs_row_is_dict(obs_row) and ("neighbors_pos" in obs_row):
        return _as_np(obs_row["neighbors_pos"])
    ids = get_neighbor_id_list(agent_id, state, obs_row)
    P = _as_np(state["positions"])
    return P[ids] if len(ids) > 0 else np.zeros((0, 2), dtype=np.float32)

def get_neighbor_velocities(agent_id: int,
                            state: Dict,
                            obs_row: Optional[Dict] = None) -> np.ndarray:
    """返回邻居速度 (K,2)"""
    if obs_row is not None and _obs_row_is_dict(obs_row) and ("neighbors_vel" in obs_row):
        return _as_np(obs_row["neighbors_vel"])
    ids = get_neighbor_id_list(agent_id, state, obs_row)
    V = _as_np(state["velocities"])
    return V[ids] if len(ids) > 0 else np.zeros((0, 2), dtype=np.float32)

def is_target_covered(agent_pos: np.ndarray,
                      target_pos: np.ndarray,
                      coverage_radius: float) -> bool:
    """单个目标是否被该 agent 覆盖"""
    d2 = float(((agent_pos - target_pos) ** 2).sum())
    return d2 <= coverage_radius * coverage_radius

def is_within_target_region(agent_id: int,
                            state: Dict,
                            obs_row: Optional[Dict] = None) -> bool:
    """
    是否“在目标区域内”（这里按“至少覆盖一个目标”定义；你也可以替换为形状区域判定）
    """
    P = get_self_position(obs_row, state, agent_id)
    T = get_targets_position(state)
    r = get_coverage_radius(state)
    if T.size == 0:
        return False
    d2 = ((P[None, :] - T) ** 2).sum(-1)
    return bool((d2 <= r * r).any())

def get_unoccupied_targets(state: Dict,
                           occupied_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    返回“未覆盖”的目标坐标 (K,2)。
    若给定 occupied_mask（形状 (M,) 的布尔向量），直接用它；否则按当前 active_agents 计算覆盖。
    """
    T = get_targets_position(state)
    if T.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if occupied_mask is not None:
        mask = np.asarray(occupied_mask, dtype=bool).reshape(-1)
        return T[~mask]
    # 计算覆盖
    idx = np.array(get_active_agents(state), dtype=int)
    if idx.size == 0:
        return T
    P = _as_np(state["positions"])[idx]
    r = get_coverage_radius(state)
    d2 = ((P[:, None, :] - T[None, :, :]) ** 2).sum(-1)  # (n,m)
    covered = (d2 <= (r * r)).any(axis=0)
    return T[~covered]

# ----------------------------- 便捷聚合（给先验策略用） -----------------------------

def extract_obs_row_from_state(state: Dict, agent_id: int) -> Dict:
    """
    从全局 state 构造一个“标准 obs_row dict”，便于 LLM 生成的函数直接使用。
    """
    P = _as_np(state["positions"])
    V = _as_np(state["velocities"])
    return {
        "self_pos": P[agent_id],
        "self_vel": V[agent_id],
        "neighbors_pos": get_neighbor_positions(agent_id, state),
        "neighbors_vel": get_neighbor_velocities(agent_id, state),
        "targets_pos": get_targets_position(state),
        "communication_range": get_communication_range(state),
        "safety_d": get_safety_distance(state),
    }

def pack_obs_array_from_state(state: Dict, agents: Iterable[int]) -> np.ndarray:
    """
    把多个 agent 的 obs_row（dict）打包成 object 数组 (N,)
    —— 这样 LLM 生成的 prior_policy 可以直接逐行读取 dict 键。
    """
    rows = [extract_obs_row_from_state(state, aid) for aid in agents]
    arr = np.empty((len(rows),), dtype=object)
    for i, r in enumerate(rows):
        arr[i] = r
    return arr

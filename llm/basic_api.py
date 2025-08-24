import numpy as np

def get_self_position(agent_id: int, state: dict) -> np.ndarray:
    """返回当前智能体的位置 (2,)"""
    return np.asarray(state["positions"][agent_id], dtype=np.float32)

def get_self_velocity(agent_id: int, state: dict) -> np.ndarray:
    """返回当前智能体的速度 (2,)"""
    return np.asarray(state["velocities"][agent_id], dtype=np.float32)

def get_neighbor_id_list(agent_id: int, state: dict) -> list[int]:
    """按通信半径返回邻居 id 列表"""
    P = np.asarray(state["positions"], dtype=np.float32)
    d2 = ((P[:,None,:] - P[None,:,:])**2).sum(-1)
    R = float(state.get("communication_range", 1.0))
    mask = (d2[agent_id] <= R*R)
    mask[agent_id] = False
    return np.where(mask)[0].tolist()

def get_targets_position(state: dict) -> np.ndarray:
    """返回目标位置数组 (M,2)"""
    return np.asarray(state.get("targets", []), dtype=np.float32)

def is_within_target_region(agent_id: int, state: dict) -> bool:
    """是否在目标覆盖范围内"""
    pos = get_self_position(agent_id, state)
    T = get_targets_position(state)
    r = float(state.get("coverage_radius", 0.5))
    if T.size == 0: return False
    d2 = ((pos[None,:] - T)**2).sum(-1)
    return bool((d2 <= r*r).any())

def get_unoccupied_targets(state: dict) -> np.ndarray:
    """返回未被覆盖的目标 (K,2)"""
    P = np.asarray(state["positions"], dtype=np.float32)
    T = get_targets_position(state)
    r = float(state.get("coverage_radius", 0.5))
    if T.size == 0: return np.zeros((0,2),dtype=np.float32)
    d2 = ((P[:,None,:] - T[None,:,:])**2).sum(-1)  # (N,M)
    covered = (d2 <= r*r).any(axis=0)
    return T[~covered]

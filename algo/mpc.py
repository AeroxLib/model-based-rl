"""
MPC算法模块 - CEM规划器 + 代价函数（加速版）
- 动力学：动作=加速度（归一化到[-1,1]）
- CEM：argpartition精英、预分配、float32、热启动、早停
- 成本评估：每步一次性缓存 agent-agent / agent-target 距离并复用
- 权重自适应：优先使用 GAT 全局特征经权重头预测的非负权重；缺失时回退启发式
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MPCConfig:
    """MPC控制器配置"""
    horizon: int = 5
    dt: float = 0.1
    max_velocity: float = 6.0
    max_acceleration: float = 2.0
    damping_factor: float = 0.98

    coverage_weight: float = 1.0
    connectivity_weight: float = 0.5
    collision_weight: float = 2.0
    formation_weight: float = 0.3
    safety_distance: float = 0.1
    use_uncertainty: bool = True

    # CEM优化参数
    num_samples: int = 100
    elite_ratio: float = 0.2
    num_iterations: int = 3

    # 启发式自适应权重（回退用）
    use_adaptive_weights: bool = True
    w_cov_max_scale: float = 3.0      # 覆盖最强增益倍数
    w_conn_boost: float = 3.0         # 断连时乘的因子
    w_col_max_scale: float = 5.0      # 碰撞最强增益倍数

    # GAT 权重头（默认开启）
    use_gat_weights: bool = True
    gat_pool: str = 'mean'            # 'mean' or 'max'
    weight_nonneg: str = 'softplus'   # 'softplus' or 'exp'
    base_weight_scale: float = 1.0    # 整体缩放，保持量纲（可微调）


class MPCController:
    """
    模型预测控制器（CEM）
    """
    def __init__(self, config: MPCConfig, world_model=None, device=None):
        self.config = config
        self.world_model = world_model   # 学习世界模型（新增支持）
        self.device = device or torch.device("cpu")
        
        # 模型融合参数
        self.use_learned_model = world_model is not None
        self.model_blend_ratio = 0.5  # 学习模型 vs 物理模型的融合比例

        # 常用别名
        self.horizon = config.horizon
        self.dt = config.dt
        self.num_samples = config.num_samples
        self.elite_ratio = config.elite_ratio
        self.num_iterations = config.num_iterations

        # 上一轮的均值（热启动）
        self._prev_mean = None

        # --- GAT 权重头以及缓存的最近一组权重（供单步代价与序列评估复用） ---
        self.weight_head: nn.Module | None = None
        self._last_weights = None  # (w_cov, w_conn, w_col, w_form)

    # ---------- 工具：距离/连通/成本快函数 ----------
    def _pairwise_d2(self, P: np.ndarray) -> np.ndarray:
        """agent-agent 的平方距离矩阵 (n,n)"""
        return ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)

    def _adj_from_d2(self, d2: np.ndarray, thr: float) -> np.ndarray:
        """平方距离 -> 邻接布尔矩阵（去对角）"""
        A = d2 <= (thr * thr)
        np.fill_diagonal(A, False)
        return A

    @staticmethod
    def _conn_cost_from_adj(adj: np.ndarray) -> float:
        """连通性检查：0 连通 / 1 不连通"""
        n = adj.shape[0]
        if n <= 1:
            return 0.0
        seen = np.zeros(n, dtype=bool)
        stack = [0]
        seen[0] = True
        while stack:
            u = stack.pop()
            nbrs = np.nonzero(adj[u])[0]
            for v in nbrs:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        return 0.0 if seen.all() else 1.0

    @staticmethod
    def _collision_cost_from_d2(d2_aa: np.ndarray, safety_distance: float) -> float:
        """碰撞成本：仅对违规对儿开方"""
        n = d2_aa.shape[0]
        if n <= 1:
            return 0.0
        iu = np.triu_indices(n, 1)
        d2_u = d2_aa[iu]
        mask = d2_u < (safety_distance * safety_distance)
        if not np.any(mask):
            return 0.0
        d_viol = np.sqrt(d2_u[mask])
        pen = (safety_distance - d_viol) ** 2
        return float(pen.sum())

    @staticmethod
    def _formation_cost_from_P(P: np.ndarray) -> float:
        """编队成本：到质心距离的方差"""
        if P.shape[0] <= 1:
            return 0.0
        c = P.mean(axis=0)
        d = np.linalg.norm(P - c, axis=1)
        return float(d.var())

    @staticmethod
    def _coverage_cost_from_d2at(d2_at: np.ndarray, cov_radius_active) -> float:
        """
        覆盖成本（未覆盖比例）。d2_at: (n_active, m_targets)
        cov_radius_active: 标量或 (n_active,)
        """
        if d2_at.size == 0:
            return 0.0
        r = np.asarray(cov_radius_active, dtype=np.float32)
        if r.ndim == 0:
            covered = (d2_at <= (r * r)).any(axis=0)
        else:
            covered = (d2_at <= (r[:, None] ** 2)).any(axis=0)
        return float(1.0 - covered.mean())

    # ---------- 启发式自适应权重（回退路径，使用缓存矩阵） ----------
    def _get_adaptive_weights_cached(
        self,
        next_pos: np.ndarray,
        P_active: np.ndarray,
        d2_aa: np.ndarray,
        adj_aa: np.ndarray,
        d2_at: np.ndarray,
        cov_r_active,
        comm_range: float,
    ):
        """用缓存矩阵计算自适应权重（无 networkx）"""
        wc = float(self.config.coverage_weight)
        wcon = float(self.config.connectivity_weight)
        wcol = float(self.config.collision_weight)
        wform = float(self.config.formation_weight)

        if not getattr(self.config, "use_adaptive_weights", False):
            return wc, wcon, wcol, wform

        # 覆盖：未覆盖比例 [0,1]
        uncovered = self._coverage_cost_from_d2at(d2_at, cov_r_active)
        wc = wc * (1.0 + (self.config.w_cov_max_scale - 1.0) * uncovered)

        # 连通：断连则放大
        conn_cost = self._conn_cost_from_adj(adj_aa)  # 0 or 1
        if conn_cost > 0.5:
            wcon = wcon * self.config.w_conn_boost

        # 最近距离：越近权重越大
        sd = float(self.config.safety_distance)
        n = d2_aa.shape[0]
        if n > 1:
            iu = np.triu_indices(n, 1)
            d2_u = d2_aa[iu]
            if d2_u.size > 0:
                min_d2 = d2_u.min()
                if np.isfinite(min_d2):
                    min_d = np.sqrt(max(0.0, min_d2))
                    ratio = max(1.0, sd / max(1e-6, min_d))
                    wcol = min(wcol * ratio, wcol * self.config.w_col_max_scale)

        return wc, wcon, wcol, wform

    # ---------- GAT 权重获取：从 state['gat_features'] 计算四权重 ----------
    def _update_weights_from_gat(self, state: Dict):
        """从 state['gat_features'] 读取全局特征 → 权重头 → 非负四权重，写入 self._last_weights"""
        self._last_weights = None  # 默认清空，避免陈旧权重误用

        if not getattr(self.config, "use_gat_weights", False):
            return

        gat = state.get("gat_features", None)
        if gat is None:
            return

        # to torch tensor
        if isinstance(gat, np.ndarray):
            gat_t = torch.from_numpy(gat).float()
        else:
            try:
                gat_t = torch.as_tensor(gat, dtype=torch.float32)
            except Exception:
                return

        # 形状：(N,F) 或 (F,)；做全局池化
        if gat_t.ndim == 2:
            if getattr(self.config, "gat_pool", "mean") == "max":
                g = gat_t.max(dim=0).values
            else:
                g = gat_t.mean(dim=0)
        else:
            g = gat_t.view(-1)

        in_dim = int(g.numel())
        if in_dim == 0:
            return

        # lazy 初始化权重头
        if self.weight_head is None:
            self.weight_head = nn.Sequential(
                nn.Linear(in_dim, 64), nn.ReLU(),
                nn.Linear(64, 32),     nn.ReLU(),
                nn.Linear(32, 4)
            ).to(self.device)

        g = g.to(self.device).view(1, -1)  # (1,in_dim)
        pred = self.weight_head(g).view(-1)  # (4,)

        # 非负化
        if getattr(self.config, "weight_nonneg", "softplus") == "exp":
            weights = torch.exp(pred)
        else:
            weights = F.softplus(pred)

        # 可选整体缩放
        scale = float(getattr(self.config, "base_weight_scale", 1.0))
        weights = (weights * scale).detach().cpu().numpy()

        # 记录
        w_cov, w_conn, w_col, w_form = [float(x) for x in weights]
        self._last_weights = (w_cov, w_conn, w_col, w_form)

    # ---------- CEM 主过程 ----------
    def plan(self, state: Dict) -> np.ndarray:
        """
        返回当前时刻的控制（第1步动作），形状 [num_agents*2]
        """
        positions = state['positions'].astype(np.float32, copy=False)
        velocities = state['velocities'].astype(np.float32, copy=False)
        targets = state['targets'].astype(np.float32, copy=False)
        active_agents = state['active_agents']
        comm_R = float(state.get('communication_range', 1.0))
        cov_R = state.get('coverage_radius', 0.5)

        # --- 每步重估：优先用 GAT 权重（若不可用则 _last_weights=None，后续回退启发式）---
        self._update_weights_from_gat(state)

        N = len(positions)
        action_dim = 2
        H, S = self.horizon, self.num_samples
        K = max(1, int(S * self.elite_ratio))

        mean = np.zeros((H, N, action_dim), dtype=np.float32)
        std  = np.full((H, N, action_dim), 0.5, dtype=np.float32)

        # 滚动热启动
        if self._prev_mean is not None and self._prev_mean.shape == mean.shape:
            mean = np.roll(self._prev_mean, -1, axis=0)
            mean[-1].fill(0.0)

        samples = np.empty((S, H, N, action_dim), dtype=np.float32)
        costs   = np.empty((S,), dtype=np.float32)
        rng = np.random.default_rng()

        elite_cost_prev = None
        for _ in range(self.num_iterations):
            # 采样 + 评估
            for s in range(S):
                samples[s] = np.clip(
                    rng.normal(loc=mean, scale=std, size=mean.shape),
                    -1.0, 1.0
                )
                costs[s] = self._evaluate_action_sequence_fast(
                    samples[s], positions, velocities, targets, active_agents, comm_R, cov_R
                )

            # 选精英（线性时间）
            elite_idx = np.argpartition(costs, K - 1)[:K]
            elite = samples[elite_idx]   # (K,H,N,2)
            mean = elite.mean(axis=0)
            std  = elite.std(axis=0) + 1e-6

            # 早停
            elite_cost = float(costs[elite_idx].mean())
            if elite_cost_prev is not None and (elite_cost_prev - elite_cost) < 1e-3:
                break
            elite_cost_prev = elite_cost

        self._prev_mean = mean.copy()
        return mean[0].reshape(-1)

    # ---------- 快速序列评估：一次缓存，多处复用 ----------
    def _evaluate_action_sequence_fast(
        self,
        action_sequence: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        targets: np.ndarray,
        active_agents,
        comm_range: float,
        cov_radius,
    ) -> float:
        total_cost = 0.0
        gamma = 0.9

        # 活跃索引与 targets（float32）
        idx = np.array(list(active_agents), dtype=int)
        T = np.asarray(targets, dtype=np.float32)

        # 覆盖半径对齐活跃索引（允许标量或数组）
        cov_r_active = cov_radius
        if isinstance(cov_radius, (list, tuple, np.ndarray)):
            rr = np.asarray(cov_radius, dtype=np.float32).reshape(-1)
            if rr.size >= positions.shape[0]:
                cov_r_active = rr[idx]
            else:
                cov_r_active = float(rr[0])
        else:
            cov_r_active = float(cov_radius)

        current_pos = positions.copy()
        current_vel = velocities.copy()

        for t in range(self.horizon):
            actions = action_sequence[t]  # (N,2)

            # 动力学推进（动作=加速度）
            next_pos, next_vel = self._predict_next_state(
                current_pos, current_vel, actions, active_agents
            )

            # 取活跃子集
            P = next_pos[idx].astype(np.float32, copy=False)

            # 一次性距离/邻接
            d2_aa = self._pairwise_d2(P)                 # (n,n)
            adj_aa = self._adj_from_d2(d2_aa, comm_range)
            d2_at = ((P[:, None, :] - T[None, :, :])**2).sum(-1) if T.size > 0 else np.zeros((P.shape[0], 0), np.float32)

            # ---- 取权重：优先使用本轮 plan 缓存的 GAT 权重；否则回退启发式 ----
            if self._last_weights is not None:
                w_cov, w_conn, w_col, w_form = self._last_weights
            else:
                w_cov, w_conn, w_col, w_form = self._get_adaptive_weights_cached(
                    next_pos, P, d2_aa, adj_aa, d2_at, cov_r_active, comm_range
                )

            # 成本（全部复用缓存）
            conn_cost = self._conn_cost_from_adj(adj_aa)                                   # 0/1
            col_cost  = self._collision_cost_from_d2(d2_aa, self.config.safety_distance)
            form_cost = self._formation_cost_from_P(P)
            cov_cost  = self._coverage_cost_from_d2at(d2_at, cov_r_active)

            step_cost = cov_cost * w_cov + conn_cost * w_conn + col_cost * w_col + form_cost * w_form
            total_cost += step_cost * (gamma ** t)

            current_pos, current_vel = next_pos, next_vel

        return float(total_cost)

    def compute_step_cost(self,
                          positions: np.ndarray,
                          velocities: np.ndarray,
                          targets: np.ndarray,
                          active_agents,
                          comm_range: float,
                          cov_radius):
        """
        公开接口：根据(通常是“一步预测后的”) positions/velocities 计算单步代价。
        代价逻辑与 _evaluate_action_sequence_fast 内的单步完全一致（覆盖/连通/碰撞/编队 + 权重）。
        """
        # 1) 活跃子集与目标
        idx = np.array(list(active_agents), dtype=int)
        if idx.size == 0:
            return 0.0
        P = positions[idx].astype(np.float32, copy=False)
        T = np.asarray(targets, dtype=np.float32)

        # 2) 覆盖半径对齐活跃索引（标量或逐机数组都兼容）
        if isinstance(cov_radius, (list, tuple, np.ndarray)):
            rr = np.asarray(cov_radius, dtype=np.float32).reshape(-1)
            if rr.size >= positions.shape[0]:
                cov_r_active = rr[idx]
            else:
                cov_r_active = float(rr[0])
        else:
            cov_r_active = float(cov_radius)

        # 3) 距离与邻接缓存
        d2_aa = self._pairwise_d2(P)                                # (n,n)
        adj_aa = self._adj_from_d2(d2_aa, float(comm_range))
        d2_at = ((P[:, None, :] - T[None, :, :])**2).sum(-1) if T.size > 0 else np.zeros((P.shape[0], 0), np.float32)

        # 4) 权重获取（与 fast 版本同源）
        if getattr(self, "_last_weights", None) is not None:
            w_cov, w_conn, w_col, w_form = self._last_weights
        else:
            w_cov, w_conn, w_col, w_form = self._get_adaptive_weights_cached(
                positions, P, d2_aa, adj_aa, d2_at, cov_r_active, float(comm_range)
            )

        # 5) 四项代价
        conn_cost = self._conn_cost_from_adj(adj_aa)                                 # 0/1
        col_cost  = self._collision_cost_from_d2(d2_aa, self.config.safety_distance)
        form_cost = self._formation_cost_from_P(P)
        cov_cost  = self._coverage_cost_from_d2at(d2_at, cov_r_active)

        step_cost = cov_cost * w_cov + conn_cost * w_conn + col_cost * w_col + form_cost * w_form
        return float(step_cost)

    # ---------- 混合动力学预测（物理模型 + 学习模型）----------
    def _predict_next_state(self, positions, velocities, actions, active_agents):
        """
        混合状态预测：结合物理模型和学习模型
        
        物理模型 (原有):
            a_norm ∈ [-1,1]^2 → a = a_norm * max_acc
            v_{t+1} = (v_t + a*dt) * damping
            x_{t+1} = x_t + v_{t+1} * dt
        
        学习模型: 从数据学习的状态转移
        
        最终输出: 两者的加权融合
        """
        # 1. 物理模型预测（保持原有逻辑）
        physics_pos, physics_vel = self._predict_physics_model(positions, velocities, actions, active_agents)
        
        # 2. 如果有学习模型，进行融合
        if self.use_learned_model and self.world_model is not None:
            try:
                # 准备学习模型的状态格式
                state = {
                    'positions': positions,
                    'velocities': velocities,
                    'active_agents': active_agents
                }
                
                # 获取动态融合比例（基于模型置信度）
                blend_ratio = self.world_model.should_use_learned_model(state, actions)
                
                # 学习模型预测
                learned_pos, learned_vel = self.world_model.predict_next_state(state, actions)
                
                # 检查学习模型是否返回有效预测（快速模式可能返回None）
                if learned_pos is None or learned_vel is None:
                    # 学习模型选择跳过预测，使用纯物理模型
                    return physics_pos, physics_vel
                
                # 加权融合: (1-α)*物理 + α*学习
                final_pos = (1 - blend_ratio) * physics_pos + blend_ratio * learned_pos
                final_vel = (1 - blend_ratio) * physics_vel + blend_ratio * learned_vel
                
                return final_pos, final_vel
                
            except Exception as e:
                # 学习模型失败时回退到物理模型
                print(f"Warning: 学习模型预测失败，回退到物理模型: {e}")
                return physics_pos, physics_vel
        else:
            # 无学习模型时使用纯物理模型
            return physics_pos, physics_vel
    
    def _predict_physics_model(self, positions, velocities, actions, active_agents):
        """原有的物理动力学模型（重构出来的函数）"""
        dt = float(self.config.dt)
        damp = float(self.config.damping_factor)
        a_max = float(self.config.max_acceleration)
        v_max = float(self.config.max_velocity)

        next_pos = positions.copy()
        next_vel = velocities.copy()

        act = np.asarray(actions, dtype=np.float32)
        if act.ndim == 1:
            act = act.reshape(-1, 2)

        for _, agent_idx in enumerate(active_agents):
            if agent_idx >= len(next_pos):
                continue
            a_norm = act[agent_idx] if agent_idx < act.shape[0] else np.zeros(2, dtype=np.float32)
            a = np.clip(a_norm, -1.0, 1.0) * a_max

            v_new = (next_vel[agent_idx] + a * dt) * damp
            spd = np.linalg.norm(v_new)
            if spd > v_max and spd > 1e-9:
                v_new = v_new * (v_max / spd)

            next_vel[agent_idx] = v_new
            next_pos[agent_idx] = next_pos[agent_idx] + v_new * dt

        return next_pos, next_vel


# ---------- 备份：向量化成本函数集合（回退/复用） ----------
class MPCCostFunctions:
    @staticmethod
    def compute_coverage_cost(positions, targets, active_agents, cov_radius):
        """未覆盖比例 ∈ [0,1]（向量化）"""
        if targets is None or len(targets) == 0:
            return 0.0
        idx = np.array(list(active_agents), dtype=int)
        if idx.size == 0:
            return 1.0
        idx = idx[idx < len(positions)]
        if idx.size == 0:
            return 1.0

        A = positions[idx].astype(np.float32, copy=False)   # (n,2)
        T = np.asarray(targets, dtype=np.float32)           # (m,2)
        d2 = ((A[:, None, :] - T[None, :, :]) ** 2).sum(-1)

        r = np.asarray(cov_radius, dtype=np.float32)
        if r.ndim == 0:
            covered = (d2 <= (r * r)).any(axis=0)
        else:
            r = r.reshape(-1)
            r = r[idx] if r.size >= positions.shape[0] else r
            covered = (d2 <= (r[:, None] ** 2)).any(axis=0)
        return float(1.0 - covered.mean())

    @staticmethod
    def compute_connectivity_cost(positions, active_agents, comm_range):
        """0 连通 / 1 不连通（NumPy + BFS）"""
        idx = np.array(list(active_agents), dtype=int)
        if idx.size <= 1:
            return 0.0
        P = positions[idx]
        d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        adj = d2 <= (comm_range * comm_range)
        np.fill_diagonal(adj, False)
        # BFS
        n = adj.shape[0]
        seen = np.zeros(n, dtype=bool); stack = [0]; seen[0] = True
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        return 0.0 if seen.all() else 1.0

    @staticmethod
    def compute_collision_cost(positions, active_agents, safety_distance=0.1):
        """碰撞成本（仅违规对儿）"""
        idx = np.array(list(active_agents), dtype=int)
        if idx.size <= 1:
            return 0.0
        P = positions[idx]
        d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        iu = np.triu_indices(d2.shape[0], 1)
        d2_u = d2[iu]
        mask = d2_u < (safety_distance * safety_distance)
        if not np.any(mask):
            return 0.0
        d_viol = np.sqrt(d2_u[mask])
        pen = (safety_distance - d_viol) ** 2
        return float(pen.sum())

    @staticmethod
    def compute_formation_cost(positions, active_agents):
        """编队成本（质心方差）"""
        idx = np.array(list(active_agents), dtype=int)
        if idx.size <= 1:
            return 0.0
        P = positions[idx]
        c = P.mean(axis=0)
        d = np.linalg.norm(P - c, axis=1)
        return float(d.var())


# 兼容：把备份成本函数绑定为方法（如需旧接口）
def _compute_coverage_cost(self, positions, targets, active_agents, cov_radius):
    return MPCCostFunctions.compute_coverage_cost(positions, targets, active_agents, cov_radius)

def _compute_connectivity_cost(self, positions, active_agents, comm_range):
    return MPCCostFunctions.compute_connectivity_cost(positions, active_agents, comm_range)

def _compute_collision_cost(self, positions, active_agents):
    return MPCCostFunctions.compute_collision_cost(positions, active_agents, self.config.safety_distance)

def _compute_formation_cost(self, positions, active_agents):
    return MPCCostFunctions.compute_formation_cost(positions, active_agents)

MPCController._compute_coverage_cost = _compute_coverage_cost
MPCController._compute_connectivity_cost = _compute_connectivity_cost
MPCController._compute_collision_cost = _compute_collision_cost
MPCController._compute_formation_cost = _compute_formation_cost




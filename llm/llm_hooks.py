# llm_hooks.py - 稳定基线；生成器会覆盖 prior_policy
import numpy as np

def _normalize(v, eps=1e-9):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, eps, None)

def prior_policy(obs_array: np.ndarray) -> np.ndarray:
    N = len(obs_array)
    actions = np.zeros((N,2), dtype=np.float32)
    P = dict(k_attr=0.8, k_rep=1.2, k_sync=0.4, k_conn=0.6,
             near_fac=1.2, conn_ratio=0.9, max_acc=1.0)

    def _parse(row):
        if isinstance(row, dict) or (hasattr(row,"keys") and "self_pos" in row):
            return (
                np.asarray(row.get("self_pos"), dtype=np.float32),
                np.asarray(row.get("self_vel"), dtype=np.float32),
                np.asarray(row.get("neighbors_pos", np.zeros((0,2)))),
                np.asarray(row.get("neighbors_vel", np.zeros((0,2)))),
                np.asarray(row.get("targets_pos",   np.zeros((0,2)))),
                float(row.get("comm_R", 1.0)),
                float(row.get("safety_d", 0.1)),
            )
        return None

    for i in range(N):
        p = _parse(obs_array[i])
        if p is None: continue
        self_pos, self_vel, nbr_pos, nbr_vel, tar_pos, comm_R, safety_d = p
        f = np.zeros(2, dtype=np.float32)

        if tar_pos.size>0:
            vec = tar_pos - self_pos[None,:]
            d = np.linalg.norm(vec, axis=1)
            j = int(np.argmin(d))
            if np.isfinite(d[j]) and d[j]>1e-6:
                f += P["k_attr"] * (vec[j]/d[j]).astype(np.float32)

        if nbr_pos.size>0:
            dv = self_pos[None,:]-nbr_pos
            dn = np.linalg.norm(dv, axis=1) + 1e-6
            m = dn < (P["near_fac"]*safety_d)
            if np.any(m):
                rep = (_normalize(dv[m]) / (dn[m][:,None]**2)).sum(0).astype(np.float32)
                f += P["k_rep"] * rep

        if nbr_vel.size>0:
            v_avg = np.mean(nbr_vel, axis=0).astype(np.float32)
            f += -P["k_sync"] * (self_vel - v_avg)

        if nbr_pos.size>0:
            dn_all = np.linalg.norm(self_pos[None,:]-nbr_pos, axis=1)
            j2 = int(np.argmin(dn_all)); dmin = float(dn_all[j2])
            if np.isfinite(dmin) and dmin > P["conn_ratio"]*comm_R:
                u = nbr_pos[j2]-self_pos
                if np.linalg.norm(u)>1e-6:
                    f += P["k_conn"] * _normalize(u[None,:])[0].astype(np.float32)

        actions[i] = np.clip(f, -P["max_acc"], P["max_acc"]).astype(np.float32)
    return actions

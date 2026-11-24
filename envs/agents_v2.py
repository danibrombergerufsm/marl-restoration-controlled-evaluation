"""
envs/agents_v2.py
==================
Agent and variants used in the experiments. A single subclass of
`MAPPOAgentWrapper` (mappo_core.py) concentrates the changes; the core
module is not modified.

Changes to the proposed model (MAPPO-GNN-PIRL):
    - uncertainty_feed: the log standard deviation predicted by the Weather
      Transformer enters the weather embedding through a residual projection
      (z_weather' = z_weather + W_s log sigma). In the first implementation, mu and
      sigma were computed but reached neither the fusion nor the policy.
    - aux_weather_coef: auxiliary probabilistic forecasting loss (Gaussian
      NLL) of the wind and of the damage risk at the NEXT step. In the first
      implementation no loss used mu/sigma, so the uncertainty heads kept
      random weights.

Learning baselines:
    - joint_ratio: "single-agent PPO" - same networks, but with the joint
      importance ratio pi = pi_DSO * pi_DG * pi_EMES (sum of log-probs)
      instead of the mean of the per-agent ratios. Tests whether the
      multi-agent factorization matters.
    - mlp_encoder: replaces the multimodal perception (GATv2 + Transformer +
      BiLSTM + cross-attention) with an MLP over the flattened observation,
      with the same output dimension (256). Tests whether the complexity of
      the perception layer pays off. Cannot be transferred between feeders of different sizes.

Ablation variants reuse the original flags (use_gnn, use_transformer,
use_temporal, use_physics_loss) and this class.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

# DG/EMES action as a fraction of the island deficit. "absolute" reproduces absolute set-points.
DER_PARAM = __import__("os").environ.get("MAPPO_DER_PARAM", "island_fraction")

# Masking of DSO actions that would violate radiality.
ACTION_MASK = __import__("os").environ.get("MAPPO_ACTION_MASK", "1") == "1"

VALUE_NORM = __import__("os").environ.get("MAPPO_VALUE_NORM", "1") == "1"

WEATHER_TARGET_DIMS = (0, 6)    # normalized wind and mean damage risk (the other inputs are constant)


VARIANTS: Dict[str, Dict] = {
    # proposed model
    "mappo_gnn_pirl": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=True, aux_weather_coef=0.1),
    # learning baselines
    "joint_ppo": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=True, aux_weather_coef=0.1, joint_ratio=True),
    "mlp_mappo": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, mlp_encoder=True),
    # ablations
    "no_gnn": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=True, aux_weather_coef=0.1, use_gnn=False),
    "no_transformer": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, use_transformer=False),
    "no_temporal": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=True, aux_weather_coef=0.1, use_temporal=False),
    "no_physics": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=True, aux_weather_coef=0.1, use_physics_loss=False),
    # ablations of the action formulation
    "no_island_action": dict(der_param="absolute", action_mask=ACTION_MASK, value_norm=VALUE_NORM,
                             uncertainty_feed=True, aux_weather_coef=0.1),
    "no_action_mask": dict(der_param=DER_PARAM, action_mask=False, value_norm=VALUE_NORM,
                           uncertainty_feed=True, aux_weather_coef=0.1),
    "no_uncertainty": dict(der_param=DER_PARAM, action_mask=ACTION_MASK, value_norm=VALUE_NORM, uncertainty_feed=False, aux_weather_coef=0.1),
}


def make_agent(mod, variant: str, seed: int):
    """Creates the agent of a variant. `use_physics_loss` must also be
    passed to the environment (see run_v2_campaign.make_env)."""
    opts = dict(VARIANTS[variant])
    cls = make_agent_class(mod)
    return cls(seed=seed, **opts)


def make_agent_class(mod):
    if hasattr(mod, "MAPPOAgentV2"):
        return mod.MAPPOAgentV2
    Base = mod.MAPPOAgentWrapper
    OBS_FAIL = bool(getattr(getattr(mod, "ENV_V2_CONFIG", None), "observe_failures", False))
    if OBS_FAIL:
        # Observable failures: 5 edge attributes (the 5th flags a damaged line). The agent builds the
        # pipeline with PerceptionConfig(); the GATv2 edge input dimension goes from 4 to 5.
        _orig_pc = mod.PerceptionConfig

        def _perception_config_v5(*a, **k):
            c = _orig_pc(*a, **k)
            c.graph.edge_input_dim = 5
            return c
        mod.PerceptionConfig = _perception_config_v5
    compute_gae, normalize_advantages = mod.compute_gae, mod.normalize_advantages

    class _MaskedLogits(nn.Module):
        """Wraps the DSO logit layer; `mask` (bool [B, A], True = admissible) is
        set by the agent before each forward/evaluate."""
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner
            self.mask = None

        def forward(self, h):
            logits = self.inner(h)
            if self.mask is not None:
                logits = logits.masked_fill(~self.mask.to(logits.device), -1e9)
            return logits

    def dso_action_mask(x, edge_attr) -> np.ndarray:
        """DSO actions that are physically admissible in the observed topology (radiality).
        Action 2k ("open tie-line k") is always admissible: it opens the tie-line if closed and,
        if already open, leaves the topology unchanged (no-op). A no-op therefore exists
        whenever some tie-line is open. 2k+1 closes tie-line k (admissible if it is open,
        undamaged, and joins two different components, i.e., without creating a loop).
        Correction of the first version (reviewer comment R1.1): only action 0 was admissible
        as a no-op, so with tie-line 0 closed the agent could not keep the topology."""
        ei = mod.EDGE_INDEX.numpy()
        n = x.shape[0]
        ties = list(mod.TIE_LINE_INDICES)
        on = edge_attr[0::2, 0] > 0.5                       # status per line (edges 2*lid, 2*lid+1)
        # with observable failures (5th attribute), closing a damaged tie-line is not admissible
        damaged = edge_attr[0::2, 4] > 0.5 if edge_attr.shape[1] > 4 else np.zeros_like(on)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for lid in np.where(on)[0]:
            u, v = int(ei[0, 2 * lid]), int(ei[1, 2 * lid])
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        mask = np.zeros(2 * len(ties), dtype=bool)
        for k, lid in enumerate(ties):
            u, v = int(ei[0, 2 * lid]), int(ei[1, 2 * lid])
            mask[2 * k] = True                              # open (or no-op if already open)
            if not on[lid] and not damaged[lid] and find(u) != find(v):
                mask[2 * k + 1] = True
        return mask

    mod.dso_action_mask = dso_action_mask

    class _UncertaintyAwareWeather(nn.Module):
        def __init__(self, inner: nn.Module, out_dim: int, in_dim: int):
            super().__init__()
            self.inner = inner
            self.proj = nn.Linear(in_dim, out_dim)
            nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)   # starts identical to the original

        def forward(self, seq):
            z, mu, sigma = self.inner(seq)
            z = z + self.proj(torch.log(sigma.clamp_min(1e-4)))
            return z, mu, sigma

    class _MLPPerception(nn.Module):
        def __init__(self, n_nodes, n_edges, out_dim=256, hidden=256):
            super().__init__()
            in_dim = n_nodes * 8 + n_edges * (2 if OBS_FAIL else 1) + 7 + 12 * 10
            self.n_nodes, self.n_edges = n_nodes, n_edges
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

        def forward(self, graph_batch, weather_seq, temporal_seq):
            B = weather_seq.size(0)
            x = graph_batch.x.view(B, -1)
            in_service = graph_batch.edge_attr[:, 0].view(B, -1)          # line status (both directions)
            edge_feats = [in_service]
            if OBS_FAIL:
                edge_feats.append(graph_batch.edge_attr[:, 4].view(B, -1))  # damaged line
            feats = torch.cat([x, *edge_feats, weather_seq[:, -1, :], temporal_seq.reshape(B, -1)], dim=-1)
            z = self.net(feats)
            return SimpleNamespace(embedding=z, weather_mu=None, weather_sigma=None)

    class MAPPOAgentV2(Base):
        def __init__(self, seed: int = 42, uncertainty_feed: bool = False, aux_weather_coef: float = 0.0,
                     joint_ratio: bool = False, mlp_encoder: bool = False, der_param: str = "absolute",
                     action_mask: bool = False, value_norm: bool = False, **kw):
            super().__init__(seed=seed, **kw)
            self.der_param = der_param
            self.action_mask = action_mask
            if action_mask:
                head = self.pipeline.actor.actors["dso"].action_head
                head.logits_head = _MaskedLogits(head.logits_head)
                self._dso_head = head
            self.buf_dso_mask: List[np.ndarray] = []
            # ValueNorm (Yu et al., 2022): the critic predicts the return normalized by a running mean
            # and standard deviation; without it the value loss (~10^3) dominated the gradient clipped
            # at norm 0.5 and the policy signal was attenuated about 1000x.
            self.value_norm = value_norm
            self.vn_mean, self.vn_var, self.vn_count = 0.0, 1.0, 1e-4
            self.uncertainty_feed = uncertainty_feed and self.use_transformer and not mlp_encoder
            self.aux_weather_coef = aux_weather_coef if (self.use_transformer and not mlp_encoder) else 0.0
            self.joint_ratio = joint_ratio
            self.mlp_encoder = mlp_encoder
            perc = self.pipeline.perception
            if self.uncertainty_feed:
                wt = perc.weather_transformer
                out_dim = perc.config.weather.output_dim
                in_dim = perc.config.weather.input_dim
                perc.weather_transformer = _UncertaintyAwareWeather(wt, out_dim, in_dim).to(self.device)
            if mlp_encoder:
                n_edges = int(mod.EDGE_INDEX.shape[1])
                self.pipeline.perception = _MLPPerception(mod.NUM_BUSES, n_edges).to(self.device)
            if self.uncertainty_feed or mlp_encoder:
                lr = self.optimizer.param_groups[0]["lr"]
                self.optimizer = torch.optim.Adam(self.pipeline.parameters(), lr=lr)
            self.variant_opts = dict(uncertainty_feed=self.uncertainty_feed, aux_weather_coef=self.aux_weather_coef,
                                     joint_ratio=joint_ratio, mlp_encoder=mlp_encoder, der_param=der_param,
                                     action_mask=action_mask, value_norm=value_norm)
            self.aux_losses: List[float] = []

        # ---- deterministic action (evaluation): mean of the Gaussians and argmax of the categoricals.
        # Without it the evaluation would sample the actions (including DSO switching), measuring
        # the exploration policy instead of the learned policy.
        def _set_mask(self, masks):
            if self.action_mask:
                self._dso_head.logits_head.mask = None if masks is None else torch.as_tensor(np.atleast_2d(masks))

        def select_action(self, obs):
            if self.action_mask:
                self._last_mask = mod.dso_action_mask(obs[0], obs[1])
                self._set_mask(self._last_mask)
            out = self._select_action_raw(obs)
            if self.der_param != "absolute":
                out["der_param"] = self.der_param       # the environment reads dg/emes as fractions of the island deficit
            return out

        def _select_action_raw(self, obs):
            if not getattr(self, "deterministic", False):
                return super().select_action(obs)
            x, edge_attr, weather_seq, temporal_seq = obs
            with torch.no_grad():
                _, routed = self._forward_pipeline(x, edge_attr, weather_seq, temporal_seq)
                out = {}
                for name in ("dso", "dg", "emes"):
                    actor = self.pipeline.actor.actors[name]
                    head = actor.action_head
                    h = head.net(actor.encode(routed["local"][name]))
                    if name == "dso":
                        a = head.logits_head(h).argmax(-1).float()
                    elif name == "dg":
                        a = head.mean_head(h)
                    else:
                        a = torch.cat([head.continuous_head(h),
                                       head.discrete_head(h).argmax(-1, keepdim=True).float()], dim=-1)
                    out[name] = a.cpu().numpy().reshape(-1)
            self._pending = None
            return out

        def store_transition(self, obs, action, reward, next_obs, done):
            if self.action_mask and self._pending is None:
                self.select_action(obs)
            mask = getattr(self, "_last_mask", None)
            super().store_transition(obs, action, reward, next_obs, done)
            if self.action_mask:
                self.buf_dso_mask.append(mask)

        def _reset_buffer(self):
            super()._reset_buffer()
            self.buf_dso_mask = []

        def _compute_value(self, obs):
            self._set_mask(None)
            return super()._compute_value(obs)

        # ---- policy loss (per agent or joint)
        def _policy_terms(self, old_lp, new_lp, entropies, adv):
            pl = self.ppo_loss
            if self.joint_ratio:
                old_j = sum(old_lp[n] for n in ("dso", "dg", "emes"))
                new_j = sum(new_lp[n] for n in ("dso", "dg", "emes"))
                policy_loss = pl.compute_policy_loss(old_j, new_j, adv)
                kl = pl.compute_kl_divergence(old_j, new_j)
                entropy = sum(entropies[n].mean() for n in ("dso", "dg", "emes"))
            else:
                policy_loss = sum(pl.compute_policy_loss(old_lp[n], new_lp[n], adv) for n in ("dso", "dg", "emes")) / 3.0
                kl = sum(pl.compute_kl_divergence(old_lp[n], new_lp[n]) for n in ("dso", "dg", "emes")) / 3.0
                entropy = sum(entropies[n].mean() for n in ("dso", "dg", "emes")) / 3.0
            return policy_loss, entropy, kl

        def update(self) -> Dict[str, float]:
            n = len(self.buf_rewards)
            if n < self.min_batch_size:
                return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
                        "grad_norm": 0.0, "aux_weather_nll": 0.0, "update_time_s": 0.0}
            t_start = time.time()
            rewards = np.array(self.buf_rewards, dtype=np.float32)
            dones = np.array(self.buf_dones, dtype=np.float32)
            values = np.array(self.buf_values, dtype=np.float32)
            last_value = 0.0 if (self._last_done or self._last_next_raw is None) else self._compute_value(self._last_next_raw)
            if self.value_norm:
                sd = float(np.sqrt(self.vn_var))
                values = values * sd + self.vn_mean                 # original scale for GAE
                last_value = last_value * sd + self.vn_mean
            advantages, returns = compute_gae(rewards, values, dones, last_value, gamma=self.gamma, gae_lambda=self.gae_lambda)
            advantages = normalize_advantages(advantages)
            if self.value_norm:
                b_mean, b_var, b_n = float(returns.mean()), float(returns.var()), len(returns)
                tot = self.vn_count + b_n
                delta = b_mean - self.vn_mean
                self.vn_mean += delta * b_n / tot
                self.vn_var = (self.vn_var * self.vn_count + b_var * b_n + delta ** 2 * self.vn_count * b_n / tot) / tot
                self.vn_count = tot
                sd = float(np.sqrt(max(self.vn_var, 1e-8)))
                returns = (returns - self.vn_mean) / sd             # targets and old values on the new scale
                values = (values - self.vn_mean) / sd
            actions_np = {k: np.stack(self.buf_actions[k]) for k in ("dso", "dg", "emes")}
            old_lp_np = {k: np.array(self.buf_old_log_probs[k], dtype=np.float32) for k in ("dso", "dg", "emes")}
            # target of the auxiliary loss: last weather row of the NEXT step of the same episode
            weather_arr = np.stack(self.buf_weather)                         # [n, 24, 7]
            next_target = np.roll(weather_arr[:, -1, :], -1, axis=0)
            aux_mask = np.concatenate([1.0 - dones[:-1], [0.0]]).astype(np.float32)

            m = {k: [] for k in ("policy_loss", "value_loss", "entropy", "kl", "grad_norm", "aux_weather_nll")}
            idx_all = np.arange(n)
            stop = False
            for _epoch in range(self.ppo_epochs):
                if stop:
                    break
                np.random.shuffle(idx_all)
                for s in range(0, n, self.minibatch_size):
                    bi = idx_all[s:s + self.minibatch_size]
                    if len(bi) < 2:
                        continue
                    weather_b = torch.tensor(weather_arr[bi], dtype=torch.float32, device=self.device)
                    temporal_b = torch.tensor(np.stack([self.buf_temporal[i] for i in bi]), dtype=torch.float32, device=self.device)
                    graph_b = self._to_graph_batch([self.buf_x[i] for i in bi], [self.buf_edge_attr[i] for i in bi])
                    emb = self.pipeline.perception(graph_b, weather_b, temporal_b)
                    z = (self.pipeline.validator.validate_and_fix(emb.embedding, "z_fused")
                         if self.pipeline.config.validate_embeddings else emb.embedding)
                    routed = self.pipeline.router.route(self.pipeline.adapter(z))
                    if self.action_mask:
                        self._set_mask(np.stack([self.buf_dso_mask[i] for i in bi]))
                    new_lp, ents, old_lp = {}, {}, {}
                    for name in ("dso", "dg", "emes"):
                        a_t = torch.tensor(actions_np[name][bi], dtype=torch.float32, device=self.device)
                        if name == "dso":
                            a_t = a_t.squeeze(-1)
                        new_lp[name], ents[name] = self.pipeline.actor.evaluate(routed["local"][name], a_t, name)
                        old_lp[name] = torch.tensor(old_lp_np[name][bi], dtype=torch.float32, device=self.device)
                    v_pred = self.pipeline.critic(routed["joint"], z)
                    adv_t = torch.tensor(advantages[bi], dtype=torch.float32, device=self.device)
                    ret_t = torch.tensor(returns[bi], dtype=torch.float32, device=self.device)
                    old_v = torch.tensor(values[bi], dtype=torch.float32, device=self.device).unsqueeze(-1)

                    policy_loss, entropy, kl = self._policy_terms(old_lp, new_lp, ents, adv_t)
                    value_loss = self.ppo_loss.compute_value_loss(v_pred, ret_t, old_v)
                    total = policy_loss + self.ppo_loss.value_coef * value_loss - self.ppo_loss.entropy_coef * entropy

                    aux = torch.tensor(0.0, device=self.device)
                    if self.aux_weather_coef > 0 and getattr(emb, "weather_mu", None) is not None:
                        d = list(WEATHER_TARGET_DIMS)
                        mu, sig = emb.weather_mu[:, d], emb.weather_sigma[:, d].clamp_min(1e-4)
                        tgt = torch.tensor(next_target[bi][:, d], dtype=torch.float32, device=self.device)
                        msk = torch.tensor(aux_mask[bi], dtype=torch.float32, device=self.device).unsqueeze(-1)
                        nll = 0.5 * ((tgt - mu) / sig) ** 2 + torch.log(sig)
                        aux = (nll * msk).sum() / msk.sum().clamp_min(1.0) / len(d)
                        total = total + self.aux_weather_coef * aux

                    self.optimizer.zero_grad()
                    total.backward()
                    gn = torch.nn.utils.clip_grad_norm_(self.pipeline.parameters(), max_norm=0.5)
                    self.optimizer.step()
                    for k, v in (("policy_loss", policy_loss), ("value_loss", value_loss), ("entropy", entropy),
                                 ("kl", kl), ("aux_weather_nll", aux)):
                        m[k].append(float(v.item()))
                    m["grad_norm"].append(float(gn))
                    if self.ppo_loss.should_stop_early(kl):
                        stop = True
                        break
            self.update_count += 1
            self._reset_buffer()
            out = {k: (float(np.mean(v)) if v else 0.0) for k, v in m.items()}
            out["update_time_s"] = float(time.time() - t_start)
            return out

    mod.MAPPOAgentV2 = MAPPOAgentV2
    return MAPPOAgentV2

"""Optional PyTorch MADDPG/DDPG/LFMCSP training skeleton.

This module is not imported by default because the current execution environment
may not have PyTorch installed.  When ``torch`` is installed, these trainers can
be used to replace the lightweight surrogate policies in ``agents.py`` while
keeping the same ``EdgeCSPEnv`` API and action-to-placement mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .env import EdgeCSPEnv

try:  # pragma: no cover - torch is optional in this workspace.
    import torch
    from torch import nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None


def require_torch():
    if torch is None:  # pragma: no cover
        raise ImportError("PyTorch is not installed. Install optional dependency with: pip install -e .[torch]")


if torch is not None:  # pragma: no cover - not executed in current environment.

    class MLP(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, hidden: Tuple[int, int] = (128, 128), final: str = "sigmoid"):
            super().__init__()
            layers: List[nn.Module] = []
            last = in_dim
            for h in hidden:
                layers.extend([nn.Linear(last, h), nn.ReLU()])
                last = h
            layers.append(nn.Linear(last, out_dim))
            self.net = nn.Sequential(*layers)
            self.final = final

        def forward(self, x):
            y = self.net(x)
            if self.final == "sigmoid":
                return torch.sigmoid(y)
            return y


    class ReplayBuffer:
        def __init__(self, capacity: int, seed: int):
            self.capacity = int(capacity)
            self.rng = np.random.default_rng(seed)
            self.storage: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
            self.pos = 0

        def add(self, obs_followers, obs_global, action, reward, next_obs_followers, next_obs_global, done):
            item = (
                np.asarray(obs_followers, dtype=np.float32),
                np.asarray(obs_global, dtype=np.float32),
                np.asarray(action, dtype=np.float32),
                float(reward),
                np.asarray(next_obs_followers, dtype=np.float32),
                np.asarray(next_obs_global, dtype=np.float32),
                bool(done),
            )
            if len(self.storage) < self.capacity:
                self.storage.append(item)
            else:
                self.storage[self.pos] = item
                self.pos = (self.pos + 1) % self.capacity

        def __len__(self):
            return len(self.storage)

        def sample(self, batch_size: int, device):
            idx = self.rng.choice(len(self.storage), size=batch_size, replace=False)
            batch = [self.storage[i] for i in idx]
            obs_f, obs_g, act, rew, next_f, next_g, done = zip(*batch)
            return (
                torch.as_tensor(np.stack(obs_f), device=device),
                torch.as_tensor(np.stack(obs_g), device=device),
                torch.as_tensor(np.stack(act), device=device),
                torch.as_tensor(np.asarray(rew, dtype=np.float32)[:, None], device=device),
                torch.as_tensor(np.stack(next_f), device=device),
                torch.as_tensor(np.stack(next_g), device=device),
                torch.as_tensor(np.asarray(done, dtype=np.float32)[:, None], device=device),
            )


    def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
        with torch.no_grad():
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


    @dataclass
    class TorchTrainResult:
        rewards: List[float]
        latencies: List[float]


    class TorchMADDPGTrainer:
        """Centralized-training/decentralized-execution MADDPG trainer."""

        def __init__(self, config: ExperimentConfig, env: EdgeCSPEnv, lr: float = 1e-3, device: str | None = None):
            require_torch()
            self.config = config
            self.env = env
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.J, self.K = config.n_agents, config.n_services
            self.obs_dim = 2 * self.K
            self.global_obs_dim = 2 * self.J * self.K
            self.global_action_dim = self.J * self.K
            self.actors = nn.ModuleList([MLP(self.obs_dim, self.K).to(self.device) for _ in range(self.J)])
            self.target_actors = nn.ModuleList([MLP(self.obs_dim, self.K).to(self.device) for _ in range(self.J)])
            self.critics = nn.ModuleList([MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device) for _ in range(self.J)])
            self.target_critics = nn.ModuleList([MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device) for _ in range(self.J)])
            for ta, a in zip(self.target_actors, self.actors):
                ta.load_state_dict(a.state_dict())
            for tc, c in zip(self.target_critics, self.critics):
                tc.load_state_dict(c.state_dict())
            self.actor_opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in self.actors]
            self.critic_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in self.critics]
            self.buffer = ReplayBuffer(config.replay_capacity, config.seed)

        def _act(self, follower_obs: List[np.ndarray], noise: float = 0.1) -> np.ndarray:
            actions = []
            with torch.no_grad():
                for j, obs in enumerate(follower_obs):
                    x = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
                    a = self.actors[j](x).cpu().numpy()[0]
                    if noise > 0:
                        a = np.clip(a + np.random.normal(0.0, noise, size=a.shape), 0.0, 1.0)
                    actions.append(a)
            return np.stack(actions)

        def _update(self) -> None:
            if len(self.buffer) < self.config.batch_size:
                return
            obs_f, obs_g, act, rew, next_f, next_g, done = self.buffer.sample(self.config.batch_size, self.device)
            act_flat = act.reshape(act.shape[0], -1)
            with torch.no_grad():
                next_actions = torch.stack([self.target_actors[j](next_f[:, j, :]) for j in range(self.J)], dim=1)
                next_flat = next_actions.reshape(next_actions.shape[0], -1)
                next_input = torch.cat([next_g, next_flat], dim=1)
            for j in range(self.J):
                q = self.critics[j](torch.cat([obs_g, act_flat], dim=1))
                with torch.no_grad():
                    target_q = rew + self.config.gamma * (1.0 - done) * self.target_critics[j](next_input)
                critic_loss = F.mse_loss(q, target_q)
                self.critic_opts[j].zero_grad()
                critic_loss.backward()
                self.critic_opts[j].step()

                cur_actions = []
                for i in range(self.J):
                    ai = self.actors[i](obs_f[:, i, :])
                    if i != j:
                        ai = ai.detach()
                    cur_actions.append(ai)
                cur_flat = torch.stack(cur_actions, dim=1).reshape(obs_f.shape[0], -1)
                actor_loss = -self.critics[j](torch.cat([obs_g, cur_flat], dim=1)).mean()
                self.actor_opts[j].zero_grad()
                actor_loss.backward()
                self.actor_opts[j].step()

                soft_update(self.target_actors[j], self.actors[j], self.config.tau)
                soft_update(self.target_critics[j], self.critics[j], self.config.tau)

        def train(self, epochs: int | None = None) -> TorchTrainResult:
            rewards, latencies = [], []
            epochs = int(epochs or self.config.epochs)
            for ep in range(epochs):
                follower_obs, leader_obs = self.env.reset()
                ep_rewards, ep_lat = [], []
                for t in range(self.config.n_time_slots):
                    action = self._act(follower_obs, noise=max(0.02, 0.25 * (1 - ep / max(epochs, 1))))
                    result = self.env.step(action)
                    next_f, next_g = result.follower_observations, result.leader_observation
                    self.buffer.add(np.stack(follower_obs), leader_obs, action, result.reward, np.stack(next_f), next_g, result.done)
                    self._update()
                    follower_obs, leader_obs = next_f, next_g
                    ep_rewards.append(result.reward)
                    ep_lat.append(result.average_latency_ms)
                rewards.append(float(np.mean(ep_rewards)))
                latencies.append(float(np.mean(ep_lat)))
            return TorchTrainResult(rewards, latencies)


    class TorchDDPGTrainer(TorchMADDPGTrainer):
        """Centralized DDPG trainer treating all ESs as one actor."""

        def __init__(self, config: ExperimentConfig, env: EdgeCSPEnv, lr: float = 1e-3, device: str | None = None):
            require_torch()
            self.config = config
            self.env = env
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.J, self.K = config.n_agents, config.n_services
            self.global_obs_dim = 2 * self.J * self.K
            self.global_action_dim = self.J * self.K
            self.actor = MLP(self.global_obs_dim, self.global_action_dim).to(self.device)
            self.target_actor = MLP(self.global_obs_dim, self.global_action_dim).to(self.device)
            self.critic = MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device)
            self.target_critic = MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device)
            self.target_actor.load_state_dict(self.actor.state_dict())
            self.target_critic.load_state_dict(self.critic.state_dict())
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
            self.buffer = ReplayBuffer(config.replay_capacity, config.seed + 17)

        def _act_global(self, leader_obs: np.ndarray, noise: float = 0.1) -> np.ndarray:
            with torch.no_grad():
                x = torch.as_tensor(leader_obs[None, :], dtype=torch.float32, device=self.device)
                a = self.actor(x).cpu().numpy()[0]
            if noise > 0:
                a = np.clip(a + np.random.normal(0.0, noise, size=a.shape), 0.0, 1.0)
            return a.reshape(self.J, self.K)

        def _update(self) -> None:
            if len(self.buffer) < self.config.batch_size:
                return
            obs_f, obs_g, act, rew, next_f, next_g, done = self.buffer.sample(self.config.batch_size, self.device)
            act_flat = act.reshape(act.shape[0], -1)
            with torch.no_grad():
                next_act = self.target_actor(next_g)
                target_q = rew + self.config.gamma * (1.0 - done) * self.target_critic(torch.cat([next_g, next_act], dim=1))
            q = self.critic(torch.cat([obs_g, act_flat], dim=1))
            loss = F.mse_loss(q, target_q)
            self.critic_opt.zero_grad(); loss.backward(); self.critic_opt.step()
            actor_loss = -self.critic(torch.cat([obs_g, self.actor(obs_g)], dim=1)).mean()
            self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
            soft_update(self.target_actor, self.actor, self.config.tau)
            soft_update(self.target_critic, self.critic, self.config.tau)

        def train(self, epochs: int | None = None) -> TorchTrainResult:
            rewards, latencies = [], []
            epochs = int(epochs or self.config.epochs)
            for ep in range(epochs):
                follower_obs, leader_obs = self.env.reset()
                ep_rewards, ep_lat = [], []
                for t in range(self.config.n_time_slots):
                    action = self._act_global(leader_obs, noise=max(0.02, 0.25 * (1 - ep / max(epochs, 1))))
                    result = self.env.step(action)
                    next_f, next_g = result.follower_observations, result.leader_observation
                    self.buffer.add(np.stack(follower_obs), leader_obs, action, result.reward, np.stack(next_f), next_g, result.done)
                    self._update()
                    follower_obs, leader_obs = next_f, next_g
                    ep_rewards.append(result.reward); ep_lat.append(result.average_latency_ms)
                rewards.append(float(np.mean(ep_rewards))); latencies.append(float(np.mean(ep_lat)))
            return TorchTrainResult(rewards, latencies)


    class TorchLFMCSPTrainer(TorchMADDPGTrainer):
        """Leader-follower MADDPG variant.

        A leader actor observes the global state and emits global action guidance;
        follower actors combine local observations with the corresponding leader
        action slice before the environment applies the common storage-feasible
        action mapping.
        """

        def __init__(self, config: ExperimentConfig, env: EdgeCSPEnv, lr: float = 1e-3, device: str | None = None):
            super().__init__(config, env, lr=lr, device=device)
            self.leader_actor = MLP(self.global_obs_dim, self.global_action_dim).to(self.device)
            self.target_leader_actor = MLP(self.global_obs_dim, self.global_action_dim).to(self.device)
            self.leader_critic = MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device)
            self.target_leader_critic = MLP(self.global_obs_dim + self.global_action_dim, 1, final="linear").to(self.device)
            self.target_leader_actor.load_state_dict(self.leader_actor.state_dict())
            self.target_leader_critic.load_state_dict(self.leader_critic.state_dict())
            self.leader_actor_opt = torch.optim.Adam(self.leader_actor.parameters(), lr=lr)
            self.leader_critic_opt = torch.optim.Adam(self.leader_critic.parameters(), lr=lr)

        def _act(self, follower_obs: List[np.ndarray], leader_obs: np.ndarray | None = None, noise: float = 0.1) -> np.ndarray:  # type: ignore[override]
            local = super()._act(follower_obs, noise=0.0)
            if leader_obs is None:
                guidance = np.zeros_like(local)
            else:
                with torch.no_grad():
                    x = torch.as_tensor(leader_obs[None, :], dtype=torch.float32, device=self.device)
                    guidance = self.leader_actor(x).cpu().numpy()[0].reshape(self.J, self.K)
            action = 0.72 * local + 0.28 * guidance
            if noise > 0:
                action = np.clip(action + np.random.normal(0.0, noise, size=action.shape), 0.0, 1.0)
            return action

        def train(self, epochs: int | None = None) -> TorchTrainResult:
            rewards, latencies = [], []
            epochs = int(epochs or self.config.epochs)
            for ep in range(epochs):
                follower_obs, leader_obs = self.env.reset()
                ep_rewards, ep_lat = [], []
                for t in range(self.config.n_time_slots):
                    action = self._act(follower_obs, leader_obs, noise=max(0.02, 0.20 * (1 - ep / max(epochs, 1))))
                    result = self.env.step(action)
                    next_f, next_g = result.follower_observations, result.leader_observation
                    self.buffer.add(np.stack(follower_obs), leader_obs, action, result.reward, np.stack(next_f), next_g, result.done)
                    self._update()
                    # Leader update from the same global experience.
                    if len(self.buffer) >= self.config.batch_size:
                        obs_f, obs_g, act, rew, next_f_t, next_g_t, done = self.buffer.sample(self.config.batch_size, self.device)
                        act_flat = act.reshape(act.shape[0], -1)
                        with torch.no_grad():
                            next_act = self.target_leader_actor(next_g_t)
                            target_q = rew + self.config.gamma * (1.0 - done) * self.target_leader_critic(torch.cat([next_g_t, next_act], dim=1))
                        q = self.leader_critic(torch.cat([obs_g, act_flat], dim=1))
                        loss = F.mse_loss(q, target_q)
                        self.leader_critic_opt.zero_grad(); loss.backward(); self.leader_critic_opt.step()
                        actor_loss = -self.leader_critic(torch.cat([obs_g, self.leader_actor(obs_g)], dim=1)).mean()
                        self.leader_actor_opt.zero_grad(); actor_loss.backward(); self.leader_actor_opt.step()
                        soft_update(self.target_leader_actor, self.leader_actor, self.config.tau)
                        soft_update(self.target_leader_critic, self.leader_critic, self.config.tau)
                    follower_obs, leader_obs = next_f, next_g
                    ep_rewards.append(result.reward); ep_lat.append(result.average_latency_ms)
                rewards.append(float(np.mean(ep_rewards))); latencies.append(float(np.mean(ep_lat)))
            return TorchTrainResult(rewards, latencies)

else:  # pragma: no cover

    class TorchMADDPGTrainer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            require_torch()

    class TorchDDPGTrainer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            require_torch()

    class TorchLFMCSPTrainer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            require_torch()

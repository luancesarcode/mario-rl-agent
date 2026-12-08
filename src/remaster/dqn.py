"""Double DQN com arquitetura dueling sobre o Stable-Baselines3.

A rede usa o mesmo tronco do PPO (NatureCNN: 3 convoluções e uma camada densa
de 512 unidades), que se divide em dois ramos: valor do estado V(s) e vantagem
de cada ação A(s, a). Assim, DQN e PPO diferem só no algoritmo.
"""
import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import CnnPolicy, QNetwork


class DuelingHead(nn.Module):
    """Q(s, a) = V(s) + A(s, a) - média_a A(s, a), com a média por amostra."""

    def __init__(self, features_dim, n_actions):
        super().__init__()
        self.value = nn.Linear(features_dim, 1)
        self.advantage = nn.Linear(features_dim, n_actions)

    def forward(self, features):
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Substitui a camada linear única do SB3 pelos dois ramos.
        self.q_net = DuelingHead(self.features_dim, int(self.action_space.n))


class DuelingCnnPolicy(CnnPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


class DoubleDuelingDQN(DQN):
    """DQN do SB3 com o alvo do Double DQN (van Hasselt; Guez; Silver, 2016).

    A rede online escolhe a melhor ação seguinte e a rede-alvo avalia essa ação,
    o que reduz a superestimação do máximo usado no DQN original.
    """

    def __init__(self, policy=DuelingCnnPolicy, *args, **kwargs):
        super().__init__(policy, *args, **kwargs)

    def double_target(self, rewards, dones, next_observations, discounts):
        next_actions = self.q_net(next_observations).argmax(dim=1, keepdim=True)
        next_q = th.gather(self.q_net_target(next_observations), dim=1, index=next_actions)
        return rewards + (1 - dones) * discounts * next_q

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = data.discounts if data.discounts is not None else self.gamma
            with th.no_grad():
                target = self.double_target(data.rewards, data.dones, data.next_observations, discounts)
            current = th.gather(self.q_net(data.observations), dim=1, index=data.actions.long())
            loss = F.smooth_l1_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))

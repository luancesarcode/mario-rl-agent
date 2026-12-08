"""Testes das recompensas e da rede, sem abrir o jogo nem treinar.

Execute com: .venv/bin/python -m unittest tests.test_remaster -v
"""
from argparse import Namespace
from pathlib import Path
import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.logger import Logger

from src.remaster import rewards
from src.remaster.dqn import DoubleDuelingDQN, DuelingHead
from src.remaster.env import MarioEnv
from src.remaster.run import FEATURES, checkpoint_list, detect_algo, new_model
from src.remaster import estudo


class StubEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(6)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0., False, False, {}


class RewardTest(unittest.TestCase):
    def test_r0_matches_original_reward(self):
        for progress, won, died in [(0, False, False), (37.5, False, False), (8, True, False), (0, False, True)]:
            original = progress / 16 - 0.01 + 15 * won - 5 * died
            self.assertAlmostEqual(rewards.compute("R0", progress, won, died, 1), original)

    def test_r1_only_counts_progress(self):
        self.assertEqual(rewards.compute("R1", 32, True, False, 2), 2)
        self.assertEqual(rewards.compute("R1", 0, False, True, 0), 0)

    def test_r2_adds_milestones_and_flag(self):
        r0 = rewards.compute("R0", 16, True, False, 1)
        r2 = rewards.compute("R2", 16, True, False, 1, milestones_crossed=2)
        self.assertAlmostEqual(r2 - r0, 2 * rewards.MILESTONE_BONUS + rewards.FLAG_BONUS)

    def test_r3_rewards_only_jump_actions(self):
        for action in range(6):
            bonus = rewards.compute("R3", 0, False, False, action) - rewards.compute("R0", 0, False, False, action)
            self.assertAlmostEqual(bonus, rewards.JUMP_BONUS if action in (2, 3) else 0)

    def test_native_reward_of_the_article(self):
        self.assertEqual(rewards.compute("RA", 0, False, False, 1, dx=8, dtime=0), 8)
        self.assertEqual(rewards.compute("RA", 0, False, False, 1, dx=8, dtime=-1), 7)
        self.assertEqual(rewards.compute("RA", 0, False, False, 5, dx=-6, dtime=0), -6)
        self.assertEqual(rewards.compute("RA", 0, False, False, 1, dx=500, dtime=0), 0)  # teleporte
        self.assertEqual(rewards.compute("RA", 0, False, True, 1, dx=-3, dtime=-1), -15)  # recorte
        self.assertEqual(rewards.compute("RA", 0, True, False, 1, dx=12, dtime=0), 12)

    def test_milestones(self):
        self.assertEqual(rewards.milestone(-10), 0)
        self.assertEqual(rewards.milestone(rewards.LEVEL_LENGTH * 0.25), 2)
        self.assertEqual(rewards.milestone(rewards.LEVEL_LENGTH * 2), rewards.MILESTONES - 1)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            rewards.compute("R9", 0, False, False, 0)


class NetworkTest(unittest.TestCase):
    def test_dueling_ignores_constant_advantage_shift(self):
        head = DuelingHead(8, 6)
        features = torch.randn(3, 8)
        before = head(features)
        with torch.no_grad():
            head.advantage.bias += 7.
        torch.testing.assert_close(head(features), before)

    def test_double_target_uses_online_argmax(self):
        model = DoubleDuelingDQN(env=StubEnv(), buffer_size=100, learning_starts=0, device="cpu")
        online = torch.tensor([[1., 5., 2.]])
        target = torch.tensor([[10., 0., 30.]])
        model.q_net = lambda _: online
        model.q_net_target = lambda _: target
        result = model.double_target(torch.tensor([[1.]]), torch.tensor([[0.]]), None, 0.5)
        torch.testing.assert_close(result, torch.tensor([[1.]]))  # 1 + 0,5 · Q_alvo(s', 1) = 1 + 0

    def test_dqn_gradient_step_on_synthetic_batch(self):
        env = StubEnv()
        model = DoubleDuelingDQN(env=env, buffer_size=64, learning_starts=0, batch_size=8,
                                 device="cpu", policy_kwargs=FEATURES)
        model.set_logger(Logger(None, []))
        for _ in range(16):
            obs, next_obs = env.observation_space.sample()[None], env.observation_space.sample()[None]
            model.replay_buffer.add(obs, next_obs, np.array([1]), np.array([0.5]), np.array([False]), [{}])
        before = [p.clone() for p in model.policy.q_net.parameters()]
        model.train(gradient_steps=1, batch_size=8)
        changed = any(not torch.equal(a, b) for a, b in zip(before, model.policy.q_net.parameters()))
        self.assertTrue(changed)

    def test_article_profile(self):
        model = new_model(Namespace(algo="ppo", seed=0, perfil="artigo"), StubEnv())
        self.assertAlmostEqual(model.learning_rate, 3e-6)
        self.assertEqual((model.n_steps, model.batch_size, model.n_epochs), (512, 64, 10))
        self.assertEqual(model.policy.pi_features_extractor.features_dim, 512)

    def test_same_trunk_in_both_algorithms(self):
        for algo in ("ppo", "dqn"):
            model = new_model(Namespace(algo=algo, seed=0), StubEnv())
            extractor = (model.policy.q_net.features_extractor if algo == "dqn"
                         else model.policy.pi_features_extractor)
            self.assertEqual(extractor.features_dim, 512)

    def test_dashboard_values_for_both_algorithms(self):
        env = MarioEnv()
        try:
            env.obs = env.observation_space.sample()
            for algo in ("ppo", "dqn"):
                env.policy = new_model(Namespace(algo=algo, seed=0), StubEnv()).policy
                probs, (layers, activations, weights) = env.display_values()
                self.assertEqual(len(probs), 6)
                self.assertAlmostEqual(sum(probs), 1, places=5)
                self.assertEqual(len(layers), len(activations))
        finally:
            env.close()


class StudyTest(unittest.TestCase):
    def test_queue_names_and_options(self):
        config = {"piloto": {"passos": 10, "sementes": [99], "execucoes": [
            {"algo": "dqn", "recompensa": "R0", "target_update": 2000},
            {"algo": "ppo", "recompensa": "VENCEDORA"}]}}
        runs = dict(estudo.runs("piloto", config, "R2"))
        self.assertEqual(set(runs), {"dqn-R0-s99-alvo2000", "ppo-R2-s99"})
        options = runs["ppo-R2-s99"]
        self.assertEqual(options[options.index("--reward") + 1], "R2")

    def test_study_config_is_valid(self):
        import tomllib
        with estudo.CONFIG.open("rb") as handle:
            config = tomllib.load(handle)
        names = [name for stage in ("piloto", "etapa1", "artigo") for name, _ in estudo.runs(stage, config, None)]
        self.assertEqual(len(names), 26)
        self.assertEqual(len(set(names)), 26)
        self.assertIn("ppo-RA-s0-artigo", names)

    def run_fake_queue(self, jobs, paralelo, free_gb):
        import threading, time
        from unittest import mock
        active, peak, lock = [0], [0], threading.Lock()
        sleep = time.sleep

        def fake_execute(name, options, args):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            sleep(0.05)
            with lock:
                active[0] -= 1

        args = Namespace(paralelo=paralelo)
        with mock.patch.object(estudo, "execute", fake_execute), \
                mock.patch.object(estudo, "available_gb", lambda: free_gb), \
                mock.patch.object(estudo.time, "sleep", lambda _: sleep(0.01)):
            estudo.run_queue(jobs, args)
        return peak[0]

    def test_parallel_limit_and_memory_guard(self):
        dqn = [(f"dqn{i}", ["--algo", "dqn"]) for i in range(4)]
        ppo = [(f"ppo{i}", ["--algo", "ppo"]) for i in range(4)]
        self.assertEqual(self.run_fake_queue(dqn, 2, free_gb=6), 2)   # 2 × 2,5 GB cabem
        self.assertEqual(self.run_fake_queue(dqn, 3, free_gb=6), 2)   # o 3º DQN não cabe
        self.assertEqual(self.run_fake_queue(ppo, 3, free_gb=6), 3)   # PPO é mais leve
        self.assertEqual(self.run_fake_queue(dqn, 2, free_gb=2), 1)   # pouca memória: um por vez

    def test_checkpoints_sorted_by_training_steps(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "checkpoints").mkdir()
            for name in ("modelo_10000_steps.zip", "modelo_0_steps.zip", "modelo_5000_steps.zip", "outro.zip"):
                (run / "checkpoints" / name).touch()
            self.assertEqual([steps for steps, _ in checkpoint_list(run)], [0, 5000, 10000])

    def test_detect_algo_from_checkpoint(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            for algo in ("ppo", "dqn"):
                path = Path(folder) / f"{algo}.zip"
                new_model(Namespace(algo=algo, seed=0), StubEnv()).save(path)
                self.assertEqual(detect_algo(path), algo)


class FlagPlanTest(unittest.TestCase):
    def test_buttons_to_actions(self):
        from src.remaster.demos import action_from_mask
        self.assertEqual([action_from_mask(m) for m in (0, 1, 3, 7, 5, 8, 9, 4)], [0, 1, 2, 3, 4, 5, 5, 0])
        self.assertIsNone(action_from_mask(2))  # pulo sem direita não existe entre as 6 ações

    def test_scripted_route(self):
        from src.remaster.demos import scripted_action
        self.assertEqual([scripted_action(i) for i in range(10)], [3] * 8 + [1] * 2)

    def test_cloning_learns_synthetic_demonstrations(self):
        import tempfile
        from src.remaster import demos
        from src.remaster.run import SpacesEnv
        rng = np.random.default_rng(0)
        obs = rng.integers(0, 255, (400, 4, 84, 84), dtype=np.uint8)
        actions = (obs[:, 0, 0, 0] > 127).astype(np.int64) * 3  # ação decidida por um pixel
        obs[:, :, :8, :8] = np.where(actions[:, None, None, None] == 3, 255, 0)
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "a.npz", obs=obs, actions=actions, win=True, distance=3000.)
            model = new_model(Namespace(algo="ppo", seed=0, perfil="mario", steps=1000), SpacesEnv())
            train, valid = demos.clone(model, Path(folder) / "*.npz", epochs=15, lr=1e-3, log=lambda _: None)
        self.assertGreater(valid, 0.9)

    def test_threaded_vec_env_steps_and_resets(self):
        from src.remaster.run import ThreadedVecEnv

        class Counter(StubEnv):
            def reset(self, *, seed=None, options=None):
                self.n = 0
                return super().reset(seed=seed)

            def step(self, action):
                self.n += 1
                obs, *_ = super().step(action)
                return obs, float(action), self.n >= 3, False, {}

        vec = ThreadedVecEnv([Counter, Counter])
        vec.reset()
        for _ in range(2):
            _, rewards, dones, _ = vec.step(np.array([1, 2]))
        self.assertEqual(list(rewards), [1., 2.])
        _, _, dones, infos = vec.step(np.array([1, 2]))
        self.assertTrue(all(dones))
        self.assertIn("terminal_observation", infos[0])
        vec.close()

    def test_right_only_actions(self):
        env = MarioEnv(n_actions=5)
        try:
            self.assertEqual(env.action_space.n, 5)
        finally:
            env.close()
        model = new_model(Namespace(algo="ppo", seed=0, perfil="mario", steps=1000),
                          type("Right", (StubEnv,), {"action_space": gym.spaces.Discrete(5)})())
        self.assertEqual(model.action_space.n, 5)

    def test_warm_learning_rate(self):
        from src.remaster.run import warm_lr
        schedule = warm_lr(100_000)
        self.assertEqual(schedule(1.0), 1e-5)    # início
        self.assertEqual(schedule(0.85), 1e-5)   # 15 mil decisões
        self.assertEqual(schedule(0.5), 1e-4)    # 50 mil decisões


if __name__ == "__main__":
    unittest.main()

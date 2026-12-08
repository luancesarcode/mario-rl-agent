"""Launch the game, play with policy advice, train PPO or DQN, evaluate or measure speed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import shutil
import time
from copy import deepcopy
import zipfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from . import demos
from .dqn import DoubleDuelingDQN
from .env import MarioEnv, ROOT
from .rewards import VARIANTS

ALGORITHMS = {"ppo": PPO, "dqn": DoubleDuelingDQN}
# Mesmo tronco nos dois algoritmos: NatureCNN com camada densa de 512 unidades.
FEATURES = dict(features_extractor_kwargs=dict(features_dim=512))
RUNS = ROOT / "results" / "runs"
# Modelos finais do Mundo 1 por reforço puro (04/12/2026) e se cada um usa --pulo-completo.
MUNDO1 = {"1-1": (ROOT / "models/ppo-rl-puro-bandeira.zip", False),
          "1-2": (ROOT / "models/ppo-rl-puro-1-2.zip", False),
          "1-3": (ROOT / "models/ppo-rl-puro-1-3.zip", True),
          "1-4": (ROOT / "models/ppo-rl-puro-1-4.zip", False)}
NOOP_MAX = 30  # decisões "Parar" aleatórias no início de cada episódio de avaliação


class ThreadedVecEnv(DummyVecEnv):
    """Vários jogos no mesmo treino: cada jogo é um processo, e os passos rodam em threads.

    O DummyVecEnv espera um jogo de cada vez. Aqui todos recebem a ação ao mesmo tempo,
    o que aproveita os 2 núcleos como as execuções paralelas da fila.
    """

    def __init__(self, env_fns):
        super().__init__(env_fns)
        self.pool = ThreadPoolExecutor(self.num_envs)

    def _step_one(self, index):
        obs, reward, terminated, truncated, info = self.envs[index].step(self.actions[index])
        done = terminated or truncated
        info["TimeLimit.truncated"] = truncated and not terminated
        reset_info = None
        if done:
            info["terminal_observation"] = obs
            obs, reset_info = self.envs[index].reset()
        return obs, reward, done, info, reset_info

    def step_wait(self):
        for index, (obs, reward, done, info, reset_info) in enumerate(
                self.pool.map(self._step_one, range(self.num_envs))):
            self.buf_rews[index], self.buf_dones[index], self.buf_infos[index] = reward, done, info
            if reset_info is not None:
                self.reset_infos[index] = reset_info
            self._save_obs(index, obs)
        return (self._obs_from_buf(), np.copy(self.buf_rews), np.copy(self.buf_dones), deepcopy(self.buf_infos))

    def close(self):
        super().close()
        self.pool.shutdown(wait=False)


class SpacesEnv(gym.Env):
    """Só os espaços de observação e ação, para criar modelos sem abrir o jogo (clonagem)."""
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(6)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros((4, 84, 84), np.uint8), {}

    def step(self, action):
        return np.zeros((4, 84, 84), np.uint8), 0., True, False, {}


def warm_lr(total, warm=20_000, low=1e-5, high=1e-4):
    """lr baixa nas primeiras `warm` decisões, para não apagar a clonagem, depois a normal."""
    def schedule(progress_remaining):
        return low if (1 - progress_remaining) * total < warm else high
    return schedule


def new_model(args, env):
    if getattr(args, "perfil", "estudo") == "mario" and getattr(args, "init", None):
        # Ajuste fino a partir da clonagem, conservador: sem bônus de entropia, lr fixa e
        # baixa, 4 épocas e clip 0,1. Com entropia 0,01 e 10 épocas, a política clonada
        # (90% de bandeiras) caiu para 12–43% em 17 mil decisões.
        return PPO("CnnPolicy", env, device="cpu", learning_rate=1e-5, n_steps=512, batch_size=64,
                   n_epochs=4, gamma=0.9, gae_lambda=1.0, ent_coef=0.0, clip_range=0.1,
                   seed=args.seed, verbose=1, policy_kwargs=FEATURES)
    if getattr(args, "perfil", "estudo") == "mario":
        # Plano da bandeira, fase 2: hiperparâmetros de implementações de PPO que
        # concluem fases de Mario (lr 1e-4, γ 0,9, GAE λ 1,0, entropia 0,01).
        return PPO("CnnPolicy", env, device="cpu", learning_rate=warm_lr(getattr(args, "steps", 100_000)),
                   n_steps=512, batch_size=64, n_epochs=10, gamma=0.9, gae_lambda=1.0,
                   ent_coef=0.01, clip_range=0.2, seed=args.seed, verbose=1, policy_kwargs=FEATURES)
    if getattr(args, "perfil", "estudo") == "artigo":
        # Método de Dario Prawara Teh (2024): só learning_rate e n_steps mudam; o resto
        # é o padrão do SB3 (batch 64, 10 épocas, clip 0,2, NatureCNN com 512).
        return PPO("CnnPolicy", env, device="cpu", learning_rate=3e-6, n_steps=512,
                   seed=args.seed, verbose=1)
    if args.algo == "ppo":
        return PPO("CnnPolicy", env, device="cpu", n_steps=getattr(args, "n_steps", 64),
                   batch_size=32, n_epochs=4, seed=args.seed, verbose=1, policy_kwargs=FEATURES)
    # Replay de 50 mil (com optimize_memory_usage, cerca de 1,4 GB). Nesse modo o SB3
    # não separa truncamento de término, então o fim por estagnação conta como término.
    return DoubleDuelingDQN(env=env, device="cpu", seed=args.seed, verbose=1,
                            learning_rate=1e-4, gamma=0.99, buffer_size=getattr(args, "buffer", 50_000),
                            # O aprendizado começa quando o ε termina de cair (10% do orçamento, até 10 mil).
                            learning_starts=min(10_000, getattr(args, "steps", 100_000) // 10),
                            # Com N jogos, 1 passo de gradiente a cada 4 transições, como com 1 jogo:
                            # train_freq conta chamadas a env.step (N transições cada).
                            batch_size=32, train_freq=4 if getattr(args, "jogos", 1) == 1 else 1,
                            gradient_steps=1 if getattr(args, "jogos", 1) == 1 else max(1, args.jogos // 4),
                            target_update_interval=getattr(args, "target_update", 10_000),
                            exploration_fraction=0.1, exploration_initial_eps=1.0,
                            exploration_final_eps=0.05, optimize_memory_usage=True,
                            replay_buffer_kwargs=dict(handle_timeout_termination=False),
                            policy_kwargs=FEATURES)


def detect_algo(path):
    """Lê no checkpoint qual algoritmo o gerou (o DQN usa a política dueling)."""
    with zipfile.ZipFile(path) as archive:
        return "dqn" if "DuelingCnnPolicy" in archive.read("data").decode("utf-8", "replace") else "ppo"


def run_name(args):
    name = f"{args.algo}-{args.reward}-s{args.seed}"
    if args.perfil in ("artigo", "mario"):
        name += f"-{args.perfil}"
        if args.init:
            name += "-bc"
        if args.acoes == "direita":
            name += "-direita"
        return name
    if args.algo == "dqn" and args.target_update != 10_000:
        name += f"-alvo{args.target_update}"
    if args.algo == "ppo" and args.n_steps != 64:
        name += f"-n{args.n_steps}"
    return name


def policy_action(model, obs, algo, rng, epsilon, deterministic=False):
    """Ação de avaliação de cada algoritmo.

    DQN: gulosa nos valores Q, com ε fixo. PPO: sorteada da própria política. No piloto,
    o argmax do PPO escolhia a mesma ação em todos os estados e dois modelos diferentes
    tiveram avaliações idênticas; a política estocástica é o que o PPO aprende.
    """
    if algo == "ppo" and deterministic:
        return int(model.predict(obs, deterministic=True)[0])
    if algo == "ppo":
        torch.manual_seed(int(rng.integers(2 ** 31)))  # sorteio reprodutível pela semente
        action, _ = model.predict(obs, deterministic=False)
        return int(action)
    action, _ = model.predict(obs, deterministic=True)
    if rng.random() < epsilon:
        return int(rng.integers(model.action_space.n))
    return int(action)


def evaluate(args, model, env, out):
    """Episódios sem aprendizado, com início aleatório (decisões Parar) e a ação de policy_action."""
    rng = np.random.default_rng(1000 + args.seed)
    kind = ("gulosa" if args.deterministico else "política estocástica") if args.algo == "ppo" \
        else f"ε-gulosa (ε = {args.epsilon})"
    print(f"Avaliação: {kind}, 0 a {args.noop_max} decisões Parar no início", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episodio", "distancia", "bandeira", "resultado", "decisoes",
                         "freq_pulo", "retorno", "noops"])
        for episode in range(args.episodes):
            obs, _ = env.reset()
            noops = int(rng.integers(0, args.noop_max + 1))
            total, done, step = 0., False, 0
            while not done:
                if step < noops:
                    action = 0
                else:
                    action = policy_action(model, obs, args.algo, rng, args.epsilon, args.deterministico)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                step += 1
                done = terminated or truncated
            writer.writerow([episode, round(info["distance"], 1), int(info["win"]), info["result"],
                             env.steps, round(info["jump_rate"], 4), round(total, 3), noops])
            handle.flush()
            if getattr(args, "mundo", False) and info["win"] and env.level == "1-4":
                env.play_out(12)  # a ponte cai com o Bowser antes de a demonstração seguir
    print(f"Avaliação salva em {out}", flush=True)


def measure(args, env):
    """Sequência fixa de ações (sem rede): mede decisões/s e grava o x de cada decisão.

    Com a mesma --seed, o modo normal e o --rapido recebem as mesmas ações. Se a física
    for igual, as duas colunas de x coincidem.
    """
    rng = np.random.default_rng(args.seed)
    # Ações em blocos de 8 decisões, com mais peso para avançar.
    plan = np.repeat(rng.choice(6, size=args.steps // 8 + 1, p=[.05, .3, .2, .2, .2, .05]), 8)
    label = "rapido" if args.rapido else "normal"
    label += "-sem-painel" if args.sem_painel else "-painel"
    label = args.nome or label
    out = ROOT / "results" / "medicao" / f"{label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, decisions, resets, start = [], 0, [], time.perf_counter()
    while decisions < args.steps:
        t = time.perf_counter()
        env.reset()
        resets.append(time.perf_counter() - t)
        done = False
        while not done and decisions < args.steps:
            _, _, terminated, truncated, info = env.step(int(plan[decisions]))
            rows.append((env.episode, decisions, int(plan[decisions]), round(env.x - env.start_x, 2),
                         info["result"] if (terminated or truncated) else ""))
            decisions += 1
            done = terminated or truncated
    total = time.perf_counter() - start
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episodio", "decisao", "acao", "x", "fim"])
        writer.writerows(rows)
    boot = sum(resets)
    summary = (f"{label}: {decisions} decisões em {total:.1f} s = {decisions / total:.1f} decisões/s "
               f"({decisions / max(total - boot, 1e-9):.1f} sem contar {boot:.1f} s de abertura e reinícios)\n"
               f"abertura do jogo: {resets[0]:.1f} s; reinícios: "
               + (", ".join(f"{r:.2f}" for r in resets[1:]) or "nenhum") + " s")
    with out.with_suffix(".txt").open("w") as handle:
        handle.write(summary + "\n")
    print(summary, f"\nTrajetória em {out}", flush=True)


def checkpoint_list(run_dir):
    """Checkpoints de uma execução em ordem de decisões de treino: [(decisões, caminho)]."""
    found = []
    for path in (run_dir / "checkpoints").glob("modelo_*_steps.zip"):
        match = re.fullmatch(r"modelo_(\d+)_steps\.zip", path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def thousands(value):
    return f"{value:,}".replace(",", ".")


def watch(args, env, base):
    """Joga com cada checkpoint em ordem, em tempo real por padrão, para gravar a evolução.

    Cada episódio é anotado em <execução>/assistir-<data>.md com o horário e o tempo
    desde o início, para localizar cada modelo na gravação.
    """
    budget = args.steps
    shown = args.checkpoints[::args.intervalo]
    if shown[-1] != args.checkpoints[-1]:
        shown.append(args.checkpoints[-1])  # sempre termina no modelo final
    notes = args.run_dir / f"assistir-{time.strftime('%Y-%m-%d-%H%M%S')}.md"
    with notes.open("w") as handle:
        handle.write(f"# {args.nome}: evolução do treino\n\n"
                     f"Algoritmo {args.algo.upper()}, recompensa {args.reward}, orçamento de "
                     f"{thousands(budget)} decisões. Um episódio por modelo, "
                     f"{'ação sorteada da política' if args.algo == 'ppo' else 'ação gulosa'}, "
                     f"{'modo rápido' if args.rapido else 'tempo real'}.\n\n"
                     "| Horário | Tempo desde o início | Modelo | Decisões de treino | Resultado | Distância |\n"
                     "| --- | --- | --- | --- | --- | --- |\n")
    start = time.monotonic()
    rng = np.random.default_rng(args.seed)
    for index, (steps, path) in enumerate(shown, 1):
        model = ALGORITHMS[args.algo].load(path, env=env, device="cpu")
        base.policy = model.policy
        print(f"[{index}/{len(shown)}] {args.nome}: {steps} decisões de treino ({steps / budget:.0%})", flush=True)
        for _ in range(args.episodes):
            clock, elapsed = time.strftime("%H:%M:%S"), time.monotonic() - start
            obs, _ = env.reset()
            done = False
            while not done:
                action = policy_action(model, obs, args.algo, rng, 0.)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            print(f"    {info['result']} em {info['distance']:.0f} px", flush=True)
            with notes.open("a") as handle:
                handle.write(f"| {clock} | {int(elapsed // 60):02d}:{int(elapsed % 60):02d} | `{path.name}` | "
                             f"{thousands(steps)} ({steps / budget:.0%}) | {info['result']} | "
                             f"{info['distance']:.0f} px |\n")
    print(f"Anotações em {notes}", flush=True)


def run_session(args, base):
    if args.mode == "treinar":
        monitor = args.run_dir / "monitor.csv"
    else:
        monitor = base.log_path.with_suffix(".monitor.csv")
    keywords = ("distance", "win", "jump_rate", "result", "spawn")
    env = Monitor(base, str(monitor), info_keywords=keywords)
    if args.mode == "treinar" and args.jogos > 1:
        # Os outros jogos não têm painel; cada um grava o próprio monitor-<n>.csv.
        extra = [Monitor(MarioEnv(reward=args.reward, fast=args.rapido, noop_max=args.noop_treino,
                                  n_actions=args.n_actions, level=args.fase, stall_penalty=args.punir_parado,
                        spawn_prob=args.partida_aleatoria if args.mode == "treinar" else 0.,
                        sticky_prob=args.acoes_pegajosas if args.mode == "treinar" else 0.,
                        full_jump=args.pulo_completo),
                         str(args.run_dir / f"jogo-{index + 2}.monitor.csv"), info_keywords=keywords)
                 for index in range(args.jogos - 1)]
        env = ThreadedVecEnv([lambda e=e: e for e in [env, *extra]])
    try:
        if args.mode == "medir":
            measure(args, base)
            return
        if args.mode == "assistir":
            watch(args, env, base)
            return
        algorithm = ALGORITHMS[args.algo]
        if args.model:
            # --lr fixa a taxa ao retomar; sem ela, o aquecimento do perfil mario
            # (1e-5 nas primeiras 20 mil decisões) se repetiria a cada retomada.
            custom = {k: v for k, v in dict(learning_rate=args.lr, ent_coef=args.ent).items() if v is not None} or None
            model = algorithm.load(args.model, env=env, device="cpu", custom_objects=custom)
            if custom:
                print(f"Retomada com lr {model.lr_schedule(1.0):g} e entropia {model.ent_coef:g}", flush=True)
        elif args.mode == "gravar":
            model = None
        else:
            model = new_model(args, env)
            if args.init:  # pesos de partida, por exemplo da clonagem de comportamento
                model.policy.load_state_dict(PPO.load(args.init, device="cpu").policy.state_dict())
                print(f"Pesos iniciais de {args.init}", flush=True)
        if args.mode == "gravar":
            demos.record(args, env, model)
            return
        base.policy = model.policy
        if args.mode == "treinar":
            (args.run_dir / "config.json").write_text(json.dumps(
                {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                indent=2, ensure_ascii=False))
            if not args.model:  # o agente antes de aprender, para o começo do vídeo
                model.save(args.run_dir / "checkpoints" / "modelo_0_steps.zip")
            model.learn(args.steps, reset_num_timesteps=not bool(args.model),
                        callback=CheckpointCallback(max(1, args.checkpoint // args.jogos),
                                                    str(args.run_dir / "checkpoints"), "modelo"))
            model.save(args.output)
            print(f"Modelo salvo em {args.output}", flush=True)
        elif args.mode == "avaliar" and args.mundo:
            # Uma fase depois da outra no mesmo painel; só o jogo reabre na fase nova.
            for fase, (path, full_jump) in MUNDO1.items():
                base.set_level(fase, full_jump)
                model = algorithm.load(path, env=env, device="cpu")
                base.policy = model.policy
                evaluate(args, model, base, args.eval_output.with_name(f"{args.eval_output.stem}-{fase}.csv"))
        elif args.mode == "avaliar":
            evaluate(args, model, base, args.eval_output)
        else:
            obs, _ = env.reset()
            while True:
                action, _ = model.predict(obs, deterministic=base.manual)
                obs, _, done, truncated, _ = env.step(action)
                if done or truncated:
                    obs, _ = env.reset()
    except (InterruptedError, EOFError, BrokenPipeError, ConnectionResetError):
        if args.mode in ("treinar", "avaliar", "medir", "assistir", "gravar") and not base.stopping.is_set():
            raise
    finally:
        env.close()


def clone_session(args):
    """Fase 1 do plano da bandeira: PPO (perfil mario) treinado por imitação, sem abrir o jogo."""
    args.perfil, args.algo = "mario", "ppo"
    model = new_model(args, SpacesEnv())
    train_acc, valid_acc = demos.clone(model, args.demos, epochs=args.epocas, seed=args.seed,
                                       log=lambda text: print(text, flush=True))
    (args.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    model.save(args.run_dir / "modelo.zip")
    model.save(args.run_dir / "checkpoints" / "modelo_0_steps.zip")
    (args.run_dir / "config.json").write_text(json.dumps(
        dict(algo="ppo", reward=args.reward, steps=1, perfil="mario", demos=args.demos, epocas=args.epocas,
             acuracia_treino=float(train_acc), acuracia_validacao=float(valid_acc)), indent=2))
    print(f"Clonagem salva em {args.run_dir / 'modelo.zip'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SMB1R • Mundo 1-1")
    parser.add_argument("mode", choices=["jogar", "agente", "treinar", "avaliar", "medir", "assistir",
                                         "gravar", "clonar"])
    parser.add_argument("--algo", choices=sorted(ALGORITHMS),
                        help="ppo ou dqn (padrão: ppo; lido do --model quando houver)")
    parser.add_argument("--reward", choices=VARIANTS, default="R0", help="variante de recompensa")
    parser.add_argument("--partida-aleatoria", type=float, default=0., metavar="P",
                        help="treino: fração dos episódios que começam num x sorteado até o ponto mais distante já alcançado")
    parser.add_argument("--acoes-pegajosas", type=float, default=0., metavar="P",
                        help="treino: probabilidade de repetir a ação anterior (sticky actions do ALE)")
    parser.add_argument("--pulo-completo", action="store_true",
                        help="enquanto o Mario sobe depois de um pulo, o botão de pulo fica pressionado (treino e avaliação)")
    parser.add_argument("--punir-parado", action="store_true", help="\"Sem avanço\" recebe a penalidade da morte")
    parser.add_argument("--fase", default="1-1", choices=["1-1", "1-2", "1-3", "1-4"], help="fase do Mundo 1")
    parser.add_argument("--steps", type=int, default=4096, help="decisões de treino (ou de medição)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, help="checkpoint para usar, retomar ou avaliar")
    parser.add_argument("--output", type=Path, help="destino do modelo treinado")
    parser.add_argument("--nome", help="nome da execução em results/runs/ ou da medição em results/medicao/")
    parser.add_argument("--checkpoint", type=int,
                        help="decisões entre checkpoints (padrão: 5%% do orçamento, 21 modelos por execução)")
    parser.add_argument("--run", help="assistir: execução em results/runs/ (nome ou caminho)")
    parser.add_argument("--intervalo", type=int, default=1, help="assistir: mostra 1 a cada N checkpoints")
    parser.add_argument("--target-update", type=int, default=10_000, help="DQN: decisões entre cópias da rede-alvo")
    parser.add_argument("--n-steps", type=int, default=64, help="PPO: decisões por atualização")
    parser.add_argument("--perfil", choices=["estudo", "artigo", "mario"], default="estudo",
                        help="artigo: PPO do post de Dario Prawara Teh; mario: PPO do plano da bandeira")
    parser.add_argument("--init", type=Path, help="treinar: modelo PPO cujos pesos iniciam o treino")
    parser.add_argument("--jogos", type=int, default=1, help="treinar: jogos no mesmo PPO (em paralelo)")
    parser.add_argument("--acoes", choices=["todas", "direita"], default="todas",
                        help="direita: 5 ações sem 'Esquerda' (RIGHT_ONLY do gym-super-mario-bros)")
    parser.add_argument("--noop-treino", type=int, help="treinar: 0 a N decisões Parar no início (padrão: 30 no perfil mario, 0 nos outros)")
    parser.add_argument("--noop-max", type=int, default=NOOP_MAX, help="avaliar: máximo de Parar no início")
    parser.add_argument("--deterministico", action="store_true", help="avaliar: PPO com a ação mais provável")
    parser.add_argument("--fonte", choices=["roteiro", "humano", "modelo"], default="roteiro",
                        help="gravar: quem joga as demonstrações")
    parser.add_argument("--todas", action="store_true", help="gravar: salva também episódios sem bandeira")
    parser.add_argument("--demos", default=str(demos.DEMOS / "*.npz"), help="clonar: arquivos de demonstração")
    parser.add_argument("--epocas", type=int, default=10, help="clonar: épocas de treino supervisionado")
    parser.add_argument("--episodes", type=int, help="episódios no modo avaliar (padrão 30) ou por checkpoint no assistir (padrão 1)")
    parser.add_argument("--epsilon", type=float, default=0.05, help="ações aleatórias no modo avaliar")
    parser.add_argument("--eval-output", type=Path, help="CSV da avaliação")
    parser.add_argument("--mundo", action="store_true",
                        help="avaliar: joga 1-1 a 1-4 em sequência com os modelos finais de models/, sem fechar o painel")
    parser.add_argument("--rapido", action="store_true",
                        help="roda o jogo sem sincronia com o tempo real (validar com o modo medir)")
    parser.add_argument("--sem-painel", action="store_true", help="não abre o painel")
    parser.add_argument("--threads", type=int, default=2, help="threads do PyTorch")
    parser.add_argument("--lr", type=float, help="treinar com --model: taxa de aprendizado fixa ao retomar")
    parser.add_argument("--buffer", type=int, default=50_000, help="DQN: transições no replay")
    parser.add_argument("--ent", type=float, help="treinar com --model: coeficiente de entropia ao retomar")
    args = parser.parse_args()
    if args.mundo:
        if args.mode != "avaliar":
            parser.error("--mundo vale para avaliar")
        args.fase, args.model = "1-1", MUNDO1["1-1"][0]
        args.pulo_completo = MUNDO1["1-1"][1]
        args.eval_output = args.eval_output or ROOT / "results" / "demo-mundo1" / "avaliacao.csv"
    if args.steps < 1:
        parser.error("--steps deve ser positivo")
    if args.mode == "avaliar" and not args.model:
        parser.error("o modo avaliar precisa de --model")
    args.episodes = args.episodes or (1 if args.mode == "assistir" else 30)
    if args.mode == "assistir":
        if not args.run:
            parser.error("o modo assistir precisa de --run (por exemplo, --run dqn-R0-s0)")
        run_dir = Path(args.run) if Path(args.run).is_dir() else RUNS / args.run
        args.checkpoints = checkpoint_list(run_dir)
        if not args.checkpoints:
            parser.error(f"nenhum checkpoint em {run_dir / 'checkpoints'}")
        if args.intervalo < 1:
            parser.error("--intervalo deve ser positivo")
        config = json.loads((run_dir / "config.json").read_text())
        # Mesma recompensa e algoritmo do treino, para o retorno do painel bater.
        args.reward, args.algo, args.steps = config["reward"], config["algo"], config["steps"]
        args.nome, args.run_dir = run_dir.name, run_dir
    if args.mode == "jogar" and args.sem_painel:
        parser.error("o modo jogar usa o painel")
    if args.model:
        found = detect_algo(args.model)
        if args.algo and args.algo != found:
            parser.error(f"{args.model} é um modelo {found}, não {args.algo}")
        args.algo = found
    args.algo = args.algo or "ppo"
    # Número de ações: o do modelo carregado, senão o pedido em --acoes.
    args.n_actions = 5 if args.acoes == "direita" else 6
    reference = args.model or (args.checkpoints[0][1] if args.mode == "assistir" else None)
    if reference:
        args.n_actions = int(ALGORITHMS[detect_algo(reference)].load(reference, device="cpu").action_space.n)
    if args.perfil == "artigo" and args.algo != "ppo":
        parser.error("o perfil artigo é PPO")
    if args.noop_treino is None:
        args.noop_treino = 30 if args.perfil == "mario" else 0
    if args.mode != "treinar":
        args.noop_treino = 0
    if args.jogos < 1:
        parser.error("--jogos deve ser positivo")
    if args.init and (args.algo != "ppo" or args.model):
        parser.error("--init vale para um PPO novo (sem --model)")
    if args.mode == "clonar":
        args.nome = args.nome or "bc-mario"
        args.run_dir = RUNS / args.nome
    if args.mode == "treinar":
        args.nome = args.nome or run_name(args)
        args.run_dir = RUNS / args.nome
        if (args.run_dir / "modelo.zip").exists() and not args.model:
            parser.error(f"{args.run_dir} já tem um modelo final; use outro --nome ou apague a pasta")
        checkpoints = args.run_dir / "checkpoints"
        if checkpoints.exists() and not args.model:
            shutil.rmtree(checkpoints)  # restos de uma execução interrompida, que recomeça do zero
        checkpoints.mkdir(parents=True, exist_ok=True)
        args.output = args.output or args.run_dir / "modelo.zip"
        args.checkpoint = args.checkpoint or max(1000, args.steps // 20)
    if args.mode == "avaliar" and not args.eval_output:
        args.eval_output = args.model.parent / f"avaliacao-{args.model.stem}.csv"

    torch.set_num_threads(args.threads)
    if args.mode == "clonar":
        clone_session(args)
        return
    human = args.mode == "jogar" or (args.mode == "gravar" and args.fonte == "humano")
    if args.sem_painel and human:
        parser.error("jogar e gravar com --fonte humano usam o painel")
    if args.mode == "gravar" and args.fonte == "modelo" and not args.model:
        parser.error("gravar com --fonte modelo precisa de --model")
    if args.sem_painel:
        base = MarioEnv(reward=args.reward, fast=args.rapido, noop_max=args.noop_treino,
                        n_actions=args.n_actions, level=args.fase, stall_penalty=args.punir_parado,
                        spawn_prob=args.partida_aleatoria if args.mode == "treinar" else 0.,
                        sticky_prob=args.acoes_pegajosas if args.mode == "treinar" else 0.,
                        full_jump=args.pulo_completo)
        try:
            run_session(args, base)
        except KeyboardInterrupt:
            pass
        return

    try:
        from .dashboard import Dashboard, tk
    except ImportError as exc:
        parser.exit(1, f"Dependência do painel indisponível: {exc}\n")
    try:
        dashboard = Dashboard("jogar" if human else args.mode, args.algo, args.fase)
    except tk.TclError as exc:
        parser.exit(1, f"O painel precisa de uma sessão gráfica: {exc}\n")
    base = MarioEnv(manual=human, dashboard=dashboard,
                    reward=args.reward, fast=args.rapido, noop_max=args.noop_treino,
                    n_actions=args.n_actions, level=args.fase, stall_penalty=args.punir_parado,
                        spawn_prob=args.partida_aleatoria if args.mode == "treinar" else 0.,
                        sticky_prob=args.acoes_pegajosas if args.mode == "treinar" else 0.,
                        full_jump=args.pulo_completo)
    try:
        dashboard.run(base, lambda: run_session(args, base))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

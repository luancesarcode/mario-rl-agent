"""Gymnasium adapter for SMB1R 1.1-stable."""
import base64
from collections import deque
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from threading import Event
import zipfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import NatureCNN

from . import rewards

ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / "Jogo_base"
MOD = Path(__file__).with_name("mod")
WINDOWS = sys.platform == "win32"


SPAWN_TOP = {"1-2": -150., "1-4": -150.}
# Trecho difícil perto da largada (deslocamento a partir da origem): metade das partidas
# sorteadas cai nele. Na 1-3 são o platô, a plataforma pequena e a subida para a árvore alta.
# Na 1-2 (03/12) são os elevadores perto do fim (2200-2500 px: ~40% das falhas).
SPAWN_ZONE = {"1-3": (280., 460.), "1-2": (2050., 2450.)}
# Partida já em movimento (x relativo à origem, y dos pés, velocidade x).
# Na 1-3: no platô baixo (chão em -64) em velocidade de corrida, como o agente chega da largada.
# Pulando no fim do platô nessa velocidade, ele passa do meio da plataforma seguinte e não alcança
# a árvore alta; precisa aprender a soltar a direita no ar. Um quarto das partidas sorteadas.
# y nulo: sobre o chão encontrado pelo raio. Desde 03/12 a faixa começa antes do platô (220 px),
# para o agente também chegar nele por conta própria, como na largada (a partida só no platô
# ensinou o trecho, mas não passou para a largada). Às 15h30 vai até 700 px: depois da subida, o
# próximo ponto de morte é o salto do fim da árvore alta, aonde ele chega correndo. Em 04/12 vai
# até 2300 px: as mortes se espalham por 800, 1100, 1500 e 2000 px.
# Na 1-2 (03/12): antes dos elevadores. Partindo parado ali o agente vence 85%, mas chegando
# correndo da largada morre muito em 2200 px. Às 17h vai de 1550 a 2450 px (os dois elevadores
# e o trecho de 1700-1800 px).
SPAWN_AIR = {"1-3": ((220., 2300.), (None, None), (130., 170.)), "1-2": ((1550., 2450.), (None, None), (130., 170.))}


class MarioEnv(gym.Env):
    def __init__(self, manual=False, max_steps=1800, dashboard=None, reward="R0", fast=False, noop_max=0, n_actions=6, level="1-1", stall_penalty=False, spawn_prob=0., sticky_prob=0., full_jump=False):
        super().__init__()
        # Início aleatório no treino: 0 a noop_max decisões "Parar" antes de o agente agir.
        self.noop_max = 0 if manual else noop_max
        if reward not in rewards.VARIANTS:
            raise ValueError(f"recompensa desconhecida: {reward}")
        self.manual = manual
        self.reward_variant = reward
        # Sem sincronia com o relógio real: um passo de física por quadro, o mais rápido possível.
        self.fast = fast and not manual
        self.dashboard = dashboard
        self.stopping = Event()
        self.max_steps = max_steps
        self.level = level
        # Ficar parado até o corte por "Sem avanço" custa como morrer (becos sem saída, ex.: Warp Zone da 1-2).
        self.stall_penalty = stall_penalty
        # Currículo de partida (só treino): com esta probabilidade, o episódio começa num x
        # sorteado entre a largada e um pouco além do ponto mais distante já alcançado.
        self.spawn_prob = 0. if manual else spawn_prob
        self.origin = self.frontier = None
        self.death_xs = deque(maxlen=200)  # onde os últimos episódios morreram (x absoluto)
        self.spawn_offset = 0.
        # Ações pegajosas (Machado et al., 2018): com esta probabilidade o jogo repete a ação
        # anterior em vez da escolhida. Só no treino; ajuda a explorar pulos longos (botão seguro).
        self.sticky_prob = 0. if manual else sticky_prob
        self.last_action = 0
        # Pulo completo: enquanto o Mario sobe depois de um pulo, o botão de pulo continua
        # pressionado mesmo que a ação escolhida não o tenha (0 e 1 viram 2, 4 vira 3). Sem isso,
        # o agente da 1-3 soltava o botão cedo e o pulo não alcançava a árvore alta.
        self.full_jump = full_jump and not manual
        self.hold_jump = False
        self.rising = False
        # 6 ações, ou 5 sem "Esquerda" (as ações 0 a 4 são o RIGHT_ONLY do gym-super-mario-bros).
        self.action_space = gym.spaces.Discrete(n_actions)
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        self.frames = deque(maxlen=4)
        self.policy = None
        self.process = self.conn = self.reader = None
        self.episode = 0
        self.total_steps = 0
        self.last_result = None
        self.profile = tempfile.TemporaryDirectory(prefix="mario-rl-")
        mods = Path(self.profile.name) / "SMB1R/mods"
        mods.mkdir(parents=True)
        # Reuse locally generated assets only when they match this installation's ROM.
        if WINDOWS:
            data_home = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
        else:
            data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        existing = data_home / "SMB1R"
        rom = existing / "baserom.nes"
        assets = existing / "resource_packs/BaseAssets"
        if rom.is_file() and assets.is_dir() and any(
            path.read_bytes() == rom.read_bytes() for path in GAME.glob("*.nes")
        ):
            shutil.copy2(rom, mods.parent / rom.name)
            shutil.copytree(assets, mods.parent / "resource_packs/BaseAssets")
        with zipfile.ZipFile(mods / "UFPE-MarioRL.zip", "w") as archive:
            for path in MOD.iterdir():
                if path.is_file():
                    archive.write(path, f"mods-unpacked/UFPE-MarioRL/{path.name}")
        (ROOT / "logs").mkdir(exist_ok=True)
        self.log_path = ROOT / "logs" / f"remaster-{os.getpid()}.log"

    def play_out(self, seconds):
        """Deixa o jogo seguir sem o agente (botões soltos) por alguns segundos, para a
        demonstração mostrar o fim da fase, como a ponte caindo com o Bowser na 1-4."""
        if not self.conn:
            return
        payload = json.dumps(dict(action=0)).encode()
        end = time.monotonic() + seconds
        try:
            self.conn.settimeout(3)
            while time.monotonic() < end:
                self.check_stop()
                self.conn.sendall(struct.pack("<H", len(payload)) + payload)
                if not self.reader.readline(30000):
                    break
        except (OSError, ValueError):
            # A cena mudou e o mod parou de mandar quadros: o próximo reset reabre o jogo.
            self.stop_game()
            return
        self.conn.settimeout(90)

    def set_level(self, level, full_jump=False):
        """Troca de fase com o painel aberto: o próximo reset reabre o jogo na fase nova."""
        self.level = level
        self.full_jump = full_jump and not self.manual
        self.origin = self.frontier = None
        self.death_xs.clear()
        self.stall_streak = 0  # o reinício leva a fase nova ao mod, que troca sem reabrir o jogo
        if self.dashboard:
            self.dashboard.stage = level

    def stop_game(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.reader:
            self.reader.close()
        if self.conn:
            self.conn.close()
        self.process = self.conn = self.reader = None

    def close(self):
        self.stop_game()
        self.profile.cleanup()

    def request_stop(self):
        self.stopping.set()
        conn = self.conn
        if conn:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check_stop(self):
        if self.stopping.is_set():
            raise InterruptedError

    def observe(self):
        self.check_stop()
        line = self.reader.readline(30000)
        if not line:
            raise EOFError(f"Jogo encerrado. Log em {self.log_path}")
        state = json.loads(line)
        self.grid = state.pop("grid", None)
        pixels = base64.b64decode(state.pop("pixels"), validate=True)
        self.frames.append(np.frombuffer(pixels, np.uint8).reshape(84, 84))
        while len(self.frames) < 4:
            self.frames.append(self.frames[-1])
        return np.stack(self.frames), state

    def soft_reset(self, spawn_x=None, spawn_air=None):
        """Pede ao mod que recomece a fase no mesmo processo. None se não der certo."""
        if not self.conn or not self.process or self.process.poll() is not None:
            return None
        try:
            command = dict(reset=True, level=self.level)
            if spawn_x is not None:
                command["spawn_x"] = float(spawn_x)
                # 1-2: o raio começa abaixo do teto, senão o Mario nasce em cima dele.
                command["spawn_top"] = SPAWN_TOP.get(self.level, -2000.)
                if spawn_air is not None:
                    command["spawn_air"] = [None if v is None else float(v) for v in spawn_air]
            payload = json.dumps(command).encode()
            self.conn.sendall(struct.pack("<H", len(payload)) + payload)
            self.conn.settimeout(60)
            observation = self.observe()
        except (OSError, EOFError, ValueError) as exc:
            if isinstance(exc, InterruptedError):
                raise
            print(f"Reinício no jogo falhou ({exc!r}); reabrindo o jogo.", flush=True)
            self.frames.clear()
            return None
        self.conn.settimeout(None if self.manual else 90)
        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.check_stop()
        self.frames.clear()
        self.episode += 1
        # Dois "Sem avanço" seguidos: o jogo pode ter ficado sem responder ao pulo depois do
        # reinício interno (visto numa avaliação: 82 episódios parados no 1º cano), então reabre.
        spawn_x = spawn_air = None
        if self.spawn_prob and self.frontier is not None and self.np_random.random() < self.spawn_prob:
            zone = SPAWN_ZONE.get(self.level)
            air = SPAWN_AIR.get(self.level)
            if air and self.np_random.random() < 0.25:
                (x0, x1), (y0, y1), (v0, v1) = air
                spawn_x = self.origin + self.np_random.uniform(x0, x1)
                y = None if y0 is None else self.np_random.uniform(y0, y1)
                spawn_air = (y, self.np_random.uniform(v0, v1))
            elif zone and self.np_random.random() < 0.5:
                spawn_x = self.origin + self.np_random.uniform(*zone)
            elif len(self.death_xs) >= 10 and self.np_random.random() < 0.5:
                # Metade das partidas sorteadas cai pouco antes de onde o agente costuma morrer.
                death = self.death_xs[int(self.np_random.integers(len(self.death_xs)))]
                spawn_x = max(self.origin + 32, death - self.np_random.uniform(32, 240))
            else:
                spawn_x = self.np_random.uniform(self.origin + 32, self.frontier + 48)
        restarted = None if getattr(self, "stall_streak", 0) >= 2 else self.soft_reset(spawn_x, spawn_air)
        if not restarted:
            self.stall_streak = 0
        if restarted:
            self.obs, info = restarted
        else:
            info = self.launch()
        self.start_x = self.best_x = info["x"]
        if self.origin is None or not (restarted and spawn_x is not None):
            self.origin = info["x"]
        self.frontier = max(self.frontier if self.frontier is not None else self.origin, self.origin)
        self.spawn_offset = self.start_x - self.origin
        self.teleported = False
        self.last_action = 0
        self.hold_jump = False
        self.rising = False
        self.y = info.get("y", 0)
        self.x = self.start_x
        self.clock = info.get("time", 0)
        self.episode_reward = 0.
        self.steps = self.stalled = self.jumps = 0
        self.milestone = 0
        print(f"Episódio {self.episode} | Mundo {info['stage']} | x={self.start_x:.1f}", flush=True)
        for _ in range(int(self.np_random.integers(0, self.noop_max + 1)) if self.noop_max else 0):
            _, _, terminated, truncated, info = self.step(0)
            if terminated or truncated:
                return self.reset()
        # As decisões "Parar" do início não contam para o episódio do agente.
        self.episode_reward = 0.
        self.steps = self.stalled = self.jumps = 0
        return self.obs, info

    def launch(self):
        self.stop_game()
        game_dir = GAME / "Windows" if WINDOWS else GAME
        executable = game_dir / ("SMB1R.exe" if WINDOWS else "SMB1R.x86_64")
        data_home_var = "APPDATA" if WINDOWS else "XDG_DATA_HOME"
        with socket.socket() as server, self.log_path.open("ab") as log:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            server.settimeout(1)
            env = dict(os.environ,
                       MARIO_RL_PORT=str(server.getsockname()[1]),
                       MARIO_RL_MANUAL=str(int(self.manual)),
                       MARIO_RL_FAST=str(int(self.fast)), MARIO_RL_LEVEL=self.level)
            env[data_home_var] = self.profile.name
            launch = [executable]
            # MARIO_RL_AUDIO=1 deixa o som do jogo ligado com o agente (vídeo com música).
            if not self.manual and os.environ.get("MARIO_RL_AUDIO") != "1":
                launch += ["--audio-driver", "Dummy"]
            if self.fast:
                launch += ["--fixed-fps", "60", "--disable-vsync"]
            elif not self.manual:
                # Agente com painel: cada quadro avança 1/60 s como no treino (a física não
                # depende de quanto a rede demora), e o VSync mantém o ritmo do relógio real.
                # Sem isso, a 1-4 (barras de fogo) morria na tela e fazia 95/100 sem ela.
                launch += ["--fixed-fps", "60"]
            if not self.dashboard and not self.manual:
                # Mesma resolução do painel, para a imagem da rede não mudar sem ele.
                launch += ["--resolution", "512x480"]
            if self.dashboard:
                self.dashboard.stage = self.level
                window_id, width, height = self.dashboard.game_window
                launch += ["--display-driver", "windows" if WINDOWS else "x11", "--wid", str(window_id),
                           "--resolution", f"{width}x{height}"]
                env["MARIO_RL_EMBED_SIZE"] = f"{width},{height}"
            self.process = subprocess.Popen(launch, cwd=game_dir, env=env, stdout=log, stderr=log)
            if self.dashboard:
                self.dashboard.expect_game(self.episode, self.process.pid)
            for _ in range(60):
                self.check_stop()
                try:
                    self.conn, _ = server.accept()
                    break
                except TimeoutError:
                    if self.process.poll() is not None:
                        break
            self.check_stop()
            if not self.conn:
                raise RuntimeError(f"O mod não conectou. Consulte {self.log_path}")
        self.conn.settimeout(90)
        self.reader = self.conn.makefile("rb")
        if self.dashboard:
            window_id = self.reader.readline(32)
            if not window_id:
                raise EOFError(f"Jogo encerrado. Log em {self.log_path}")
            self.dashboard.attach_game(self.episode, int(window_id))
        self.obs, info = self.observe()
        if self.manual:
            self.conn.settimeout(None)  # The player may leave the game paused.
        return info

    @torch.no_grad()
    def display_values(self):
        if self.policy is None:
            return (), None
        tensor, _ = self.policy.obs_to_tensor(self.obs)
        # DQN: a rede Q tem o próprio extrator; PPO: o extrator da política.
        dqn = hasattr(self.policy, "q_net")
        extractor = self.policy.q_net.features_extractor if dqn else self.policy.pi_features_extractor
        processed = preprocess_obs(tensor, self.policy.observation_space,
                                   normalize_images=self.policy.normalize_images)
        weights = []
        activations = []
        captions = []
        if isinstance(extractor, NatureCNN):
            convolution = extractor.cnn(processed)
            activations.append(convolution[0])
            weights.append(extractor.linear[0].weight)
            captions.append("Conv 3")
            latent = extractor.linear(convolution)
        else:
            latent = extractor(processed)

        caption = "Projeção" if isinstance(extractor, NatureCNN) else "Entrada"
        hidden = 0
        for layer in () if dqn else self.policy.mlp_extractor.policy_net:
            if isinstance(layer, torch.nn.Linear):
                activations.append(latent[0])
                weights.append(layer.weight)
                captions.append(caption)
                hidden += 1
                caption = f"Oculta {hidden}"
            latent = layer(latent)
        activations.append(latent[0])
        captions.append(caption)
        if dqn:
            # Para o DQN, as barras mostram softmax(Q): a ação de maior valor fica mais alta.
            head = self.policy.q_net.q_net
            weights.append(head.advantage.weight)
            probs = torch.softmax(head(latent), dim=-1)[0]
        else:
            weights.append(self.policy.action_net.weight)
            probs = self.policy._get_action_dist_from_latent(latent).distribution.probs[0]

        # Pick real units working backward from the action outputs: the ones that carry the
        # most signal right now (|weight| x activation). Choosing by weight alone showed units
        # that were off in this frame, so the gold decision path had nothing to draw.
        selected = torch.arange(probs.numel(), device=probs.device)
        shown_activations = []
        shown_weights = []
        for values, matrix in reversed(list(zip(activations, weights))):
            outgoing = matrix[selected]
            signal = outgoing.abs().sum(dim=0) * values.abs()
            selected = signal.topk(min(7, values.numel())).indices.sort().values
            visible = outgoing[:, selected]
            shown_weights.append((visible / visible.abs().max().clamp_min(1e-6)).tolist())
            shown_activations.append((values[selected].abs() / values.abs().max().clamp_min(1e-6)).tolist())
        layers = [(name, values.numel()) for name, values in zip(captions, activations)]
        return probs.tolist(), (layers, shown_activations[::-1], shown_weights[::-1])

    def metrics(self):
        return dict(episode=self.episode, current=self.x - self.start_x,
                    best=self.best_x - self.start_x, reward=self.episode_reward,
                    total_steps=self.total_steps, last_result=self.last_result)

    def step(self, action):
        self.check_stop()
        if self.dashboard:
            probs, diagram = self.display_values()
            self.dashboard.publish(self.grid, int(action), probs, diagram, self.metrics())
        if self.sticky_prob and self.np_random.random() < self.sticky_prob:
            action = self.last_action
        # Desde 03/12 o pulo completo só prende o botão em pulos começados sem corrida (2); o pulo
        # com corrida (3) volta a ter altura variável. Na 1-3, um pulo curto em velocidade máxima é
        # o que pousa no meio da plataforma antes da árvore alta, e o pulo sempre completo o
        # impedia. A política já usa 3 no fim do platô e quase nunca 2 (0%), então o pulo
        # variável fica no 3: 3 seguido de 4 já é um pulo curto.
        if self.full_jump and self.rising and self.hold_jump:
            action = {0: 2, 1: 2, 4: 3}.get(int(action), int(action))
        self.hold_jump = int(action) == 2 or (self.hold_jump and int(action) in rewards.JUMP_ACTIONS)
        self.last_action = int(action)
        payload = json.dumps(dict(action=int(action))).encode()
        try:
            self.conn.sendall(struct.pack("<H", len(payload)) + payload)
            self.obs, info = self.observe()
        except (OSError, EOFError, ValueError) as exc:
            if self.manual or isinstance(exc, InterruptedError):
                raise
            # Jogo travado ou fechado no meio do episódio: encerra o episódio sem recompensa;
            # o próximo reset reabre o jogo (soft_reset falha sem processo).
            print(f"Jogo sem resposta ({exc!r}); episódio cortado e jogo reaberto.", flush=True)
            self.stop_game()
            info = dict(distance=self.best_x - self.start_x + self.spawn_offset, jump_rate=self.jumps / max(1, self.steps),
                        result="Erro do jogo", win=False, dead=False, x=self.x, spawn=self.spawn_offset)
            self.last_result = (self.episode, "Erro do jogo", info["distance"], self.episode_reward)
            return self.obs, 0., False, True, info
        self.steps += 1
        self.total_steps += 1
        dx, self.x = info["x"] - self.x, info["x"]
        self.rising = info.get("y", 0) < getattr(self, "y", 0) - 0.5
        self.y = info.get("y", 0)
        dtime, self.clock = info.get("time", self.clock) - self.clock, info.get("time", self.clock)
        if dx < -100 and not info["dead"]:
            # Teleporte por cano (ex.: saída lateral da 1-2 leva a uma área com x menor). Desloca a
            # origem para a distância continuar igual e o avanço voltar a contar a partir daqui.
            self.start_x -= self.best_x - self.x
            self.best_x = self.x
            self.teleported = True
        progress = max(0, self.x - self.best_x)
        self.best_x += progress
        self.stalled = self.stalled + 1 if progress < 0.01 else 0
        won, died = info["win"], info["dead"]
        # 1-2: depois do cano de saída (x ≈ 2.428) só há o teto até a Warp Zone, cujos canos pedem
        # "baixo", ação que o agente não tem. Chegar lá antes do teleporte conta como morte.
        # Em cima do cano de saída (x >= 2.416, y <= -78) o Mario fica preso: sem "esquerda" não
        # volta para a boca do cano, e esperar 150 decisões de "Sem avanço" só gastava treino.
        if self.level == "1-2" and not self.teleported and (
                self.x > 2470 or (self.x >= 2416 and info.get("y", 0) <= -78)):
            died = True
            info["dead"] = True
        milestone = rewards.milestone(self.best_x - self.start_x)
        crossed, self.milestone = max(0, milestone - self.milestone), max(milestone, self.milestone)
        self.jumps += int(action) in rewards.JUMP_ACTIONS
        reward = rewards.compute(self.reward_variant, progress, won, died, action, crossed, dx, dtime)
        self.episode_reward += reward
        terminated = bool(won or died)
        truncated = not self.manual and not terminated and (self.steps >= self.max_steps or self.stalled >= 150)
        if truncated and self.stall_penalty and self.stalled >= 150:
            reward -= rewards.DEATH
            self.episode_reward -= rewards.DEATH
        if not self.teleported:
            self.frontier = max(self.frontier, self.best_x)
        info["distance"] = self.best_x - self.start_x + self.spawn_offset
        info["spawn"] = self.spawn_offset
        info["jump_rate"] = self.jumps / self.steps
        if terminated or truncated:
            if won:
                result = "Bandeira"
            elif died:
                result = "Morte"
            elif self.steps >= self.max_steps:
                result = "Limite de decisões"
            else:
                result = "Sem avanço"
            info["result"] = result
            if (died or result == "Sem avanço") and not self.teleported:
                self.death_xs.append(self.x)
            self.stall_streak = getattr(self, "stall_streak", 0) + 1 if result == "Sem avanço" else 0
            self.last_result = (self.episode, result, info["distance"], self.episode_reward)
            if self.dashboard:
                self.dashboard.publish_metrics(self.metrics())
        return self.obs, reward, terminated, truncated, info

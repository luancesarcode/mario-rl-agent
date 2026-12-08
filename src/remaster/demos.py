"""Demonstrações e clonagem de comportamento (plano-bandeira.md, fase 1).

Uma demonstração é um episódio gravado como pares (observação, ação): a observação
é a mesma pilha 4×84×84 que a rede recebe, e a ação é uma das 6 do agente. A
clonagem treina a política do PPO por aprendizado supervisionado (entropia cruzada)
para imitar essas ações.
"""
import glob
from pathlib import Path
import time

import numpy as np
import torch as th

from .env import ROOT

DEMOS = ROOT / "results" / "demos"

# Ações do agente pelos bits do mod (direita 1, pulo 2, corrida 4, esquerda 8).
MASK_TO_ACTION = {0: 0, 1: 1, 3: 2, 7: 3, 5: 4}


def action_from_mask(mask):
    """Ação mais próxima dos botões do jogador, ou None se não houver equivalente.

    Qualquer combinação com esquerda vira "Esquerda"; corrida sozinha vira "Parar".
    Pulo sem direita não existe entre as 6 ações e o quadro é descartado.
    """
    mask = int(mask)
    if mask & 8:
        return 5
    if mask == 4:
        return 0
    return MASK_TO_ACTION.get(mask)


def scripted_action(step):
    """Roteiro que termina o 1-1: "Correr + pulo" em 8 de cada 10 decisões, "Direita" nas outras."""
    return 3 if step % 10 < 8 else 1


def save_episode(source, observations, actions, info, folder=DEMOS):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{source}-{time.strftime('%Y%m%d-%H%M%S')}-{len(actions)}.npz"
    np.savez_compressed(path, obs=np.asarray(observations, np.uint8), actions=np.asarray(actions, np.int64),
                        win=bool(info["win"]), distance=float(info["distance"]))
    return path


def record(args, env, model=None):
    """Grava episódios de uma fonte: roteiro, humano (modo jogar) ou modelo.

    Só episódios que chegam à bandeira são salvos, a menos que --todas seja usado.
    """
    rng = np.random.default_rng(args.seed)
    saved = 0
    for episode in range(args.episodes):
        obs, _ = env.reset()
        noops = int(rng.integers(0, 31)) if args.fonte != "humano" else 0
        observations, actions, step, done = [], [], 0, False
        while not done:
            if step < noops:
                action = 0
            elif args.fonte == "roteiro":
                action = scripted_action(step - noops)
            elif args.fonte == "modelo":
                action = int(model.predict(obs, deterministic=True)[0])
            else:
                action = 0  # ignorada no modo manual: quem joga é a pessoa
            previous = obs
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if args.fonte == "humano":
                # Os botões lidos ao fim das 4 quadros são a decisão tomada a partir de `previous`.
                action = action_from_mask(info.get("buttons", 0))
            if step >= noops and action is not None:
                observations.append(previous)
                actions.append(action)
            step += 1
        verdict = "bandeira" if info["win"] else f"{info['result'].lower()} em {info['distance']:.0f} px"
        if info["win"] or args.todas:
            path = save_episode(args.fonte, observations, actions, info)
            saved += 1
            print(f"Demonstração {episode + 1}: {verdict}, {len(actions)} pares, salva em {path}", flush=True)
        else:
            print(f"Demonstração {episode + 1}: {verdict}, descartada", flush=True)
    print(f"{saved} de {args.episodes} episódios salvos em {DEMOS}", flush=True)


def load(pattern):
    files = sorted(glob.glob(str(pattern)))
    if not files:
        raise FileNotFoundError(f"nenhuma demonstração em {pattern}")
    episodes = [np.load(path) for path in files]
    return files, episodes


def clone(model, pattern, epochs=10, batch_size=64, lr=3e-4, seed=0, log=print):
    """Treina a política do PPO para imitar as demonstrações (entropia cruzada).

    Separa 10% dos pares para validação e devolve a acurácia final nos dois conjuntos.
    """
    files, episodes = load(pattern)
    obs = np.concatenate([e["obs"] for e in episodes])
    actions = np.concatenate([e["actions"] for e in episodes])
    log(f"{len(files)} demonstrações, {len(actions)} pares; ações: "
        + ", ".join(f"{a}={np.mean(actions == a):.0%}" for a in range(6)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(actions))
    cut = max(1, len(order) // 10)
    valid, train = order[:cut], order[cut:]
    policy = model.policy
    optimizer = th.optim.Adam(policy.parameters(), lr=lr)

    def accuracy(index):
        policy.set_training_mode(False)
        hits = 0
        with th.no_grad():
            for start in range(0, len(index), 256):
                part = index[start:start + 256]
                dist = policy.get_distribution(th.as_tensor(obs[part]).float())
                hits += (dist.distribution.probs.argmax(1).numpy() == actions[part]).sum()
        return hits / len(index)

    for epoch in range(epochs):
        policy.set_training_mode(True)
        losses = []
        for start in range(0, len(train), batch_size):
            part = train[start:start + batch_size]
            _, log_prob, _ = policy.evaluate_actions(th.as_tensor(obs[part]).float(),
                                                     th.as_tensor(actions[part]))
            loss = -log_prob.mean()
            optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(loss.item())
        rng.shuffle(train)
        log(f"época {epoch + 1}/{epochs}: perda {np.mean(losses):.3f}, "
            f"acurácia treino {accuracy(train):.1%}, validação {accuracy(valid):.1%}")
    return accuracy(train), accuracy(valid)

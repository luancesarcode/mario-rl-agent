"""Figura de eficiência de amostras: taxa de bandeiras no treino × decisões de RL.

Uso: .venv/bin/python notebooks/fig_eficiencia.py
Saída: results/figuras/eficiencia-amostras.png (e .csv com os pontos)

Séries:
- PPO puro, semente 0: partes 1 (0–240 mil), 2 (240 mil–2,14 mi) e 3 (2,14 mi em diante, recozida);
- PPO puro, sementes 1 e 2 (do zero + recozimento), se já existirem;
- clonagem + PPO (o eixo x conta só as decisões de RL; a clonagem usou ~8 mil pares do roteiro);
- DQN com 16 jogos e 3 mi decisões (mesmo protocolo do PPO puro), se já existir;
- DQN da etapa 1 (8 execuções, 100 mil decisões e 1 jogo, média por faixa de decisões).
"""
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "figuras"
WINDOW = 200  # episódios na média móvel

# Paleta categórica de referência (skill dataviz), em ordem fixa.
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def episodes(run):
    """Episódios de todos os jogos de uma execução, em ordem de término, com decisões acumuladas."""
    rows = []
    for path in glob.glob(str(RUNS / run / "*monitor.csv")):
        with open(path) as handle:
            next(handle)
            rows += [(float(r["t"]), int(r["l"]), r["win"] == "True") for r in csv.DictReader(handle)]
    rows.sort()
    steps = np.cumsum([r[1] for r in rows])
    wins = np.array([r[2] for r in rows], float)
    return steps, wins


def chain(parts):
    """Concatena partes retomadas: cada uma começa no checkpoint de onde a seguinte saiu."""
    xs, ys = [], []
    for run, start, stop in parts:
        if not (RUNS / run).is_dir():
            return None
        steps, wins = episodes(run)
        steps = steps + start
        keep = steps <= (stop if stop else np.inf)
        xs.append(steps[keep])
        ys.append(wins[keep])
    return np.concatenate(xs), np.concatenate(ys)


def rolling(x, y, window=WINDOW):
    """Média móvel; nos primeiros episódios, a média de todos os anteriores."""
    c = np.concatenate(([0.], np.cumsum(y)))
    i = np.arange(1, len(y) + 1)
    start = np.maximum(0, i - window)
    return x, (c[i] - c[start]) / (i - start)


def dqn_mean(bins=np.linspace(0, 100_000, 21)):
    rates = []
    for run in sorted(glob.glob(str(RUNS / "dqn-R*-s[0-9]-alvo2000"))):
        steps, wins = episodes(Path(run).name)
        if steps.size and steps[-1] >= 90_000:
            idx = np.digitize(steps, bins)
            rates.append([wins[idx == i].mean() if (idx == i).any() else np.nan for i in range(1, len(bins))])
    centers = (bins[1:] + bins[:-1]) / 2
    return centers, np.nanmean(rates, axis=0), len(rates)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    series = []
    s0 = chain([("ppo-R0-s0-mario-direita", 0, 240_000),
                ("ppo-R0-s0-mario-direita-parte2", 240_000, 2_140_000),
                ("ppo-R0-s0-mario-direita-parte3", 2_140_000, None)])
    series.append(("PPO puro, semente 0", s0, BLUE, "-"))
    for seed, color in ((1, VIOLET), (2, YELLOW)):
        s = chain([(f"ppo-R0-s{seed}-mario-direita", 0, None),
                   (f"ppo-R0-s{seed}-mario-direita-recozido", 2_000_000, None)])
        if s is None:
            s = chain([(f"ppo-R0-s{seed}-mario-direita", 0, None)])
        if s is not None:
            series.append((f"PPO puro, semente {seed}", s, color, "-"))
    dqn = chain([("dqn-R0-s0-16jogos-3mi", 0, None)])
    if dqn is not None:
        series.append(("DQN, 16 jogos, semente 0", dqn, AQUA, "-"))
    bc = chain([("ppo-R1-s0-mario-bc", 0, None)])
    series.append(("Clonagem + PPO", bc, ORANGE, "-"))

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    rows = []
    for label, data, color, style in series:
        if data is None:
            continue
        x, y = rolling(*data)
        ax.plot(x, 100 * y, color=color, lw=2, ls=style, label=label)
        if not label.startswith("PPO puro"):  # as três sementes terminam juntas; ficam só na legenda
            ax.annotate(label, (x[-1], 100 * y[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        rows += [(label, int(a), float(b)) for a, b in zip(x[::50], y[::50])]
    cx, cy, n = dqn_mean()
    ax.plot(cx, 100 * cy, color=GREEN, lw=2, marker="o", ms=4, label=f"DQN, etapa 1 (100 mil, 1 jogo; média de {n})")
    rows += [(f"DQN etapa 1", int(a), float(b)) for a, b in zip(cx, cy)]

    # Recozimento: semente 0 em 2,14 mi; sementes 1 e 2 em 2 mi.
    ax.axvspan(2_000_000, 2_140_000, color=GRID, lw=0)
    ax.axvline(2_000_000, color=MUTED, lw=1, ls="--")
    ax.text(2_000_000, 101, "recozimento do PPO (lr 3e-5, entropia 0,001) ", fontsize=8, color=MUTED,
            va="bottom", ha="right")
    ax.axhline(90, color=GRID, lw=1, zorder=0)
    ax.text(150_000, 91, "critério ideal (90%)", fontsize=8, color=MUTED)

    ax.set_xscale("log")
    ax.set_xlim(1_000, None)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Decisões de reforço (escala log)", color=TEXT)
    ax.set_ylabel(f"Bandeiras no treino (%, média de {WINDOW} episódios)", color=TEXT)
    ax.set_title("Mundo 1-1: taxa de bandeiras durante o treino", color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.6))
    fig.text(0.01, 0.01, "Clonagem pura (sem RL): 30/30 com a ação mais provável, 27/30 sorteada, "
             "a partir de ~8 mil pares de demonstração.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "eficiencia-amostras.png")
    with open(OUT / "eficiencia-amostras.csv", "w", newline="") as handle:
        csv.writer(handle).writerows([("serie", "decisoes", "taxa_bandeira"), *rows])
    print(f"Figura em {OUT / 'eficiencia-amostras.png'}")


if __name__ == "__main__":
    main()

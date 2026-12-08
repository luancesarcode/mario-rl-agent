"""Fila de execuções do estudo: treina e avalia cada configuração de configs/estudo.toml.

Exemplos:
    .venv/bin/python -m src.remaster.estudo piloto --listar
    .venv/bin/python -m src.remaster.estudo piloto
    .venv/bin/python -m src.remaster.estudo etapa1 --paralelo 2
    .venv/bin/python -m src.remaster.estudo etapa2 --recompensa R2
    .venv/bin/python -m src.remaster.estudo resumo
    .venv/bin/python -m src.remaster.estudo etapa1 --assistir   # evolução de cada execução, para gravar

Execuções com modelo final e avaliação já gravados são puladas. Uma execução
interrompida recomeça do zero (o replay do DQN não é salvo).

Com --paralelo N, até N execuções rodam ao mesmo tempo, cada uma com o próprio
jogo, e a saída de cada uma vai para results/runs/<nome>/saida.log. Uma execução
só começa se a memória livre comportar o pico estimado dela (MEMORIA_GB) somado
ao das que já estão rodando.
"""
import argparse
import csv
import statistics
import subprocess
import sys
import threading
import time
import tomllib

from .env import ROOT, WINDOWS
from .rewards import VARIANTS

CONFIG = ROOT / "configs" / "estudo.toml"
RUNS = ROOT / "results" / "runs"
DEFAULTS = {"target_update": 10_000, "n_steps": 64, "perfil": "estudo"}
# Pico estimado por execução: jogo (~0,35 GB), PyTorch e SB3 (~0,5 GB), painel e,
# no DQN, o replay de 50 mil observações 4×84×84 (~1,4 GB).
MEMORIA_GB = {"dqn": 2.5, "ppo": 1.0}
FOLGA_GB = 0.8


class Interrompida(Exception):
    """A execução terminou sem gravar o resultado (janela fechada ou Ctrl+C)."""


def available_gb():
    if WINDOWS:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def runs(stage, config, winner):
    section = config[stage]
    for seed in section["sementes"]:
        for entry in section["execucoes"]:
            reward = entry["recompensa"]
            if reward == "VENCEDORA":
                if winner is None:
                    sys.exit("A etapa 2 precisa de --recompensa (a vencedora da etapa 1).")
                reward = winner
            name = f"{entry['algo']}-{reward}-s{seed}"
            options = []
            for key, default in DEFAULTS.items():
                value = entry.get(key, default)
                options += [f"--{key.replace('_', '-')}", str(value)]
                if value != default:
                    name += {"target_update": "-alvo", "n_steps": "-n", "perfil": "-"}[key] + str(value)
            yield name, ["--algo", entry["algo"], "--reward", reward, "--seed", str(seed),
                         "--steps", str(section["passos"]), "--nome", name, *options]


def execute(name, options, args):
    folder = RUNS / name
    model, evaluation = folder / "modelo.zip", folder / "avaliacao-modelo.csv"
    common = ["--sem-painel"] if args.sem_painel else []
    common += [] if args.tempo_real else ["--rapido"]
    common += ["--threads", str(args.threads)]
    base = [sys.executable, "-m", "src.remaster.run"]

    def call(command):
        if args.paralelo == 1:
            return subprocess.run(command, cwd=ROOT).returncode
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "saida.log").open("a") as log:
            return subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode

    if not model.exists():
        print(f"{time.strftime('%H:%M')} ▶ treinando {name}", flush=True)
        code = call([*base, "treinar", *options, *common])
        if not model.exists():  # erro, janela fechada ou Ctrl+C: o treino parou sem modelo final
            raise Interrompida(f"{name}: treino parou sem modelo final (código {code})")
    if not evaluation.exists():
        print(f"{time.strftime('%H:%M')} ▶ avaliando {name}", flush=True)
        reward = options[options.index("--reward") + 1]
        seed = options[options.index("--seed") + 1]
        code = call([*base, "avaliar", "--model", str(model), "--reward", reward, "--seed", seed,
                     "--episodes", str(args.episodios), *common])
        if not evaluation.exists():
            raise Interrompida(f"{name}: avaliação parou sem resultado (código {code})")
    print(f"{time.strftime('%H:%M')} ✔ {name} concluída", flush=True)


def run_queue(jobs, args):
    """Roda até --paralelo execuções ao mesmo tempo, respeitando a memória livre."""
    pending = list(jobs)
    running = {}   # nome -> (thread, memória reservada em GB)
    failures = []
    stop = threading.Event()
    budget = available_gb() - FOLGA_GB

    def work(name, options):
        try:
            execute(name, options, args)
        except Exception as exc:  # noqa: BLE001 - a fila registra e para de abrir execuções
            failures.append(str(exc))
            stop.set()

    try:
        while pending or running:
            for name in [n for n, (t, _) in running.items() if not t.is_alive()]:
                del running[name]
            while pending and not stop.is_set() and len(running) < args.paralelo:
                name, options = pending[0]
                need = MEMORIA_GB[options[options.index("--algo") + 1]]
                reserved = sum(memory for _, memory in running.values())
                if running and reserved + need > budget:
                    break  # espera uma execução terminar para liberar memória
                if not running and need > budget:
                    print(f"Aviso: só {budget + FOLGA_GB:.1f} GB livres; {name} pode precisar de {need} GB.")
                pending.pop(0)
                thread = threading.Thread(target=work, args=(name, options), daemon=True)
                thread.start()
                running[name] = (thread, need)
            if stop.is_set() and not running:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        stop.set()
        print("\nInterrompendo as execuções em andamento…", flush=True)
        for thread, _ in running.values():
            thread.join(timeout=60)
    for failure in failures:
        print("✖", failure)
    if failures or pending:
        print("Fila interrompida. Rode o mesmo comando para continuar (as concluídas são puladas).")


def summary():
    """Tabela rápida da avaliação final de cada execução concluída."""
    print(f"{'execução':32} {'distância média':>16} {'conclusão':>10} {'pulos':>7} {'1ª bandeira (decisões)':>24}")
    for folder in sorted(RUNS.glob("*")):
        evaluation = folder / "avaliacao-modelo.csv"
        if not evaluation.exists():
            continue
        with evaluation.open() as handle:
            rows = list(csv.DictReader(handle))
        first = "> orçamento"
        monitor = folder / "monitor.csv"
        if monitor.exists():
            with monitor.open() as handle:
                next(handle)  # comentário do Monitor
                total = 0
                for row in csv.DictReader(handle):
                    total += int(row["l"])
                    if row["win"] == "True":
                        first = str(total)
                        break
        distance = statistics.mean(float(r["distancia"]) for r in rows)
        wins = statistics.mean(int(r["bandeira"]) for r in rows)
        jumps = statistics.mean(float(r["freq_pulo"]) for r in rows)
        print(f"{folder.name:32} {distance:16.1f} {wins:10.0%} {jumps:7.2f} {first:>24}")


def main():
    parser = argparse.ArgumentParser(description="Fila de execuções do estudo")
    parser.add_argument("etapa", choices=["piloto", "etapa1", "etapa2", "artigo", "resumo"])
    parser.add_argument("--recompensa", choices=VARIANTS, help="vencedora da etapa 1 (etapa 2)")
    parser.add_argument("--sem-painel", action="store_true", help="não abre o painel")
    parser.add_argument("--tempo-real", action="store_true",
                        help="roda o jogo no relógio real (o padrão é o modo rápido, validado em results/medicao/)")
    parser.add_argument("--episodios", type=int, default=30, help="episódios na avaliação final")
    parser.add_argument("--listar", action="store_true", help="só mostra as execuções e o estado de cada uma")
    parser.add_argument("--paralelo", type=int, default=1, help="execuções ao mesmo tempo")
    parser.add_argument("--threads", type=int, help="threads do PyTorch por execução (padrão: 4 ÷ paralelo)")
    parser.add_argument("--assistir", action="store_true",
                        help="em vez de treinar, mostra os checkpoints de cada execução em ordem (para o vídeo)")
    parser.add_argument("--intervalo", type=int, default=1, help="--assistir: 1 a cada N checkpoints")
    args = parser.parse_args()
    if args.paralelo < 1:
        parser.error("--paralelo deve ser positivo")
    args.threads = args.threads or max(1, 4 // args.paralelo)
    if args.etapa == "resumo":
        summary()
        return
    with CONFIG.open("rb") as handle:
        config = tomllib.load(handle)
    if args.assistir:
        for name, _ in runs(args.etapa, config, args.recompensa):
            if not (RUNS / name / "checkpoints").is_dir():
                print(f"{name}: sem checkpoints, pulando")
                continue
            command = [sys.executable, "-m", "src.remaster.run", "assistir", "--run", name,
                       "--intervalo", str(args.intervalo)]
            if subprocess.run(command, cwd=ROOT).returncode != 0:
                break
        return
    jobs = []
    for name, options in runs(args.etapa, config, args.recompensa):
        folder = RUNS / name
        state = ("concluída" if (folder / "avaliacao-modelo.csv").exists() else
                 "falta avaliar" if (folder / "modelo.zip").exists() else "pendente")
        if args.listar:
            print(f"{name:32} {state:14} {' '.join(options)}")
        elif state != "concluída":
            jobs.append((name, options))
    if not args.listar:
        run_queue(jobs, args)


if __name__ == "__main__":
    main()

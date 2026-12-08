# Mario RL Agent

Agente de aprendizado por reforço que joga as quatro fases do Mundo 1 de **Super Mario Bros. Remastered**. O agente decide a partir dos quadros do jogo. Um painel acompanha a partida, as probabilidades das ações do PPO, o avanço na fase e a recompensa acumulada.

![Painel do agente durante um salto entre plataformas na fase 1-3](docs/painel-1-3.png)

## Como executar no Windows

Os modelos treinados acompanham o projeto. Para jogar, prepare o Remastered e uma ROM própria de *Super Mario Bros.* original para NES.

1. Na página do projeto no GitHub, clique em **Code → Download ZIP** e extraia o pacote. Você também pode clonar o repositório se já usa Git.
2. No Windows 10 ou 11 de 64 bits, instale o Python 3.12 de 64 bits com Tcl/Tk e Python Launcher. [Instalador do Python](https://www.python.org/downloads/release/python-31210/#files)
3. Extraia o pacote do Remastered 1.1 para `Jogo_base/Windows/`, na mesma pasta em que está `Instalar-Windows.bat`. Deixe sua ROM descompactada (`.nes`) ao lado de `SMB1R.exe`. Se você já tem a pasta `Jogo_base/` da entrega, pode copiá-la inteira para o projeto e seguir para o próximo passo. [Pacote oficial Windows.zip](https://github.com/JHDev2006/Super-Mario-Bros.-Remastered-Public/releases/download/1.1-stable/Windows.zip) · [Guia do Remastered sobre a ROM](https://github.com/JHDev2006/Super-Mario-Bros.-Remastered-Public/wiki/Frequently-Asked-Questions#how-can-i-dump-a-rom-of-super-mario-bros-to-play-smb1r)
4. Dê dois cliques em `Instalar-Windows.bat`. Com internet, ele cria o ambiente `.venv` e instala as dependências, incluindo o PyTorch para CPU. Aguarde a mensagem **Tudo pronto**. [Ajuda para erros de DLL](LEIA-ME-Windows.txt)
5. Abra `Assistir-IA.bat` para ver o PPO jogar o **Mundo 1-1** ou `Jogar.bat` para jogar com sugestões do agente no painel. O jogo pode levar alguns instantes para gerar os recursos a partir da ROM antes de abrir a fase.

Confira se os arquivos ficaram nas pastas abaixo. Mantenha também as DLLs do `Windows.zip` ao lado do executável.

```text
mario-rl-agent/
├── Instalar-Windows.bat
├── Assistir-IA.bat
├── Jogar.bat
└── Jogo_base/
    └── Windows/
        ├── SMB1R.exe
        ├── SMB1R.pck
        └── sua-rom.nes
```

No modo manual, clique na área do jogo para dar foco ao teclado. Use as **setas** para mover, **Z** para pular e **X** para correr. Feche o painel para encerrar a sessão. Os registros do jogo ficam em `logs/`.

### Assistir às quatro fases

Com o ambiente instalado, rode este comando no PowerShell a partir da raiz do repositório. Ele carrega a política final de cada fase, seleciona a ação mais provável e executa um episódio por fase com o painel aberto.

```powershell
.\.venv\Scripts\python.exe -m src.remaster.run avaliar --mundo --episodes 1 --deterministico --noop-max 0
```

## Como o agente funciona

O módulo Godot envia dados do jogo ao ambiente Python por um socket local. A política recebe os quatro quadros mais recentes em escala de cinza, com resolução de 84 × 84 pixels. As políticas finais escolhem entre cinco ações discretas que combinam avanço, salto e corrida. A recompensa principal, R0, premia novo avanço horizontal e a conclusão da fase, com penalidades por decisão e morte.

O estudo compara **PPO** e **Double DQN com arquitetura dueling** na fase 1-1 e avalia as políticas finais de PPO nas quatro fases. [Artigo do projeto](docs/artigo-mario-rl.pdf)

## Resultados do estudo

Cada célula mostra o número de conclusões em 100 episódios. A avaliação variou de 0 a 30 decisões de espera na largada. A seleção gulosa usa a ação mais provável e a seleção amostrada sorteia a ação segundo as probabilidades da política.

| Fase | Evento de conclusão | PPO guloso | PPO amostrado |
| --- | --- | ---: | ---: |
| 1-1 | Bandeira | 100/100 | 98/100 |
| 1-2 | Saída do trecho subterrâneo | 100/100 | 92/100 |
| 1-3 | Bandeira | 100/100 | 81/100 |
| 1-4 | Machado no castelo | 95/100 | 90/100 |

Para avaliar o Mundo 1, use o comando abaixo. Ele grava um CSV por fase em `results/avaliacoes/`. Para avaliar com ações amostradas, retire `--deterministico` e mude o nome de saída para `amostrada.csv`.

```powershell
.\.venv\Scripts\python.exe -m src.remaster.run avaliar --mundo --episodes 100 --deterministico --noop-max 30 --sem-painel --rapido --eval-output results/avaliacoes/gulosa.csv
```

## Estrutura do projeto

| Caminho | Conteúdo |
| --- | --- |
| [`src/remaster/`](src/remaster/) | Ambiente Gymnasium, painel, recompensas, treinamento, avaliação e integração Godot |
| [`models/`](models/) | Modelos PPO prontos para jogar as quatro fases e para o modo manual |
| [`configs/estudo.toml`](configs/estudo.toml) | Configuração do estudo experimental |
| [`results/`](results/) | Registros de treinamento e demonstrações gravadas |
| [`tests/`](tests/) | Testes automatizados das recompensas, redes, configuração e utilitários |
| [`docs/`](docs/) | Artigo do projeto e captura do painel |

Para rodar os testes e consultar as opções da linha de comando:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.remaster.run --help
```

Projeto final da disciplina de Inteligência Artificial, Departamento de Engenharia Elétrica da UFPE, semestre 2026.2. Autoria de **Luan César de Souza Nascimento** e **Rebeka Raquel Costa Lima**.

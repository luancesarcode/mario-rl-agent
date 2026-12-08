"""Variantes de recompensa do estudo (artigo, seção 2.2).

R0 é a recompensa original do projeto. As demais partem dela e usam a mesma
escala (pontos por bloco de 16 px), sem recorte, para que a comparação não
dependa da magnitude. Os bônus marcados "piloto" são fixados no teste piloto e
não mudam depois.
"""

VARIANTS = ("R0", "R1", "R2", "R3", "RA")

BLOCK = 16            # pixels de novo avanço por ponto
STEP_COST = 0.01      # desconto por decisão
DEATH = 5             # penalidade de morte
FLAG = 15             # bônus da bandeira

LEVEL_LENGTH = 3133   # distância da largada à bandeira, medida nos logs (px)
MILESTONES = 10       # marcos em 10%, 20%, ..., 90% da fase
MILESTONE_BONUS = 5   # R2, piloto
FLAG_BONUS = 15       # R2, extra além de FLAG, piloto
JUMP_BONUS = 0.5      # R3, piloto: cerca de metade do avanço médio por decisão correndo

# RA: recompensa nativa do gym-super-mario-bros, usada no post de Dario Prawara Teh
# (2024): r = v + c + d, recortada em [-15, 15]. v = Δx desde a decisão anterior
# (zerado em saltos maiores que MAX_DX, como teleportes de cano), c = variação do
# relógio da fase (≤ 0) e d = -15 na morte.
NATIVE_CLIP = 15
NATIVE_DEATH = 15
MAX_DX = 20           # px por decisão (4 quadros); o gym zera |Δx| > 5 por quadro

# Índices de ação com o botão de pulo (MASKS no mod: direita+pulo, direita+pulo+corrida).
JUMP_ACTIONS = frozenset({2, 3})


def milestone(distance):
    """Índice do último marco alcançado (0 antes de 10%, no máximo 9)."""
    return min(int(max(0., distance) * MILESTONES // LEVEL_LENGTH), MILESTONES - 1)


def native(dx, dtime, died):
    """Recompensa nativa do gym-super-mario-bros (variante RA)."""
    v = dx if abs(dx) <= MAX_DX else 0.
    return max(-NATIVE_CLIP, min(NATIVE_CLIP, v + min(0., dtime) - NATIVE_DEATH * died))


def compute(variant, progress, won, died, action, milestones_crossed=0, dx=0., dtime=0.):
    """Recompensa de uma decisão.

    progress: pixels de avanço além do máximo do episódio (>= 0).
    milestones_crossed: marcos cruzados pela primeira vez nesta decisão.
    dx, dtime: variação de x e do relógio desde a decisão anterior (só RA).
    """
    if variant == "RA":
        return native(dx, dtime, died)
    advance = progress / BLOCK
    if variant == "R1":
        return advance
    base = advance - STEP_COST + FLAG * won - DEATH * died
    if variant == "R0":
        return base
    if variant == "R2":
        return base + MILESTONE_BONUS * milestones_crossed + FLAG_BONUS * won
    if variant == "R3":
        return base + JUMP_BONUS * (int(action) in JUMP_ACTIONS)
    raise ValueError(f"variante desconhecida: {variant}")

r"""
geometry.py

Geometria dos dois sensores de distância (ToF) nas pontas da estrutura (texto do TCC).

                A ───────L─────── B          A = sensor 1 (ESQUERDA)  -> mede h1 = AC
                 \ 60°        60° /          B = sensor 2 (DIREITA)   -> mede h2 = BD
              h1  \            /  h2         ℓ = distância A–B; L = ponto médio de AB
                   C ·──M───· D              CD = reta tangente (aproximação da superfície)
                      \    /                 M = onde o eixo do RGB (LE) cruza CD
                       \  /
                        E                    E = cruzamento dos eixos dos sensores
                                             (triângulo ABE equilátero, lado ℓ)

Eixos: x ao longo da estrutura (de A para B) e z perpendicular a ela, para a superfície.

    p = ℓ − h1,   q = ℓ − h2                          (CE e DE)
    CD = √(p² + q² − p·q)                             (lei dos cossenos, 60° em E)
    β = arccos( (2p − q) / (2·CD) )                   (ângulo em C do triângulo CDE)
    α = 60° − β                                       (inclinação da estrutura com CD)
    EM = √3·p·q / (p + q)
    H = LM = (√3/2)·ℓ − EM                            (distância do RGB até CD)

α > 0 quando o sensor da DIREITA (h2) mede MAIS que o da esquerda.
"""

import json
import math
import os
from dataclasses import dataclass, field

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_NAME = "geometry_config.json"

S3 = math.sqrt(3.0)
COS60 = 0.5
SIN60 = S3 / 2.0


# ---------------------------------------------------------------- configuração
AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def axes_ok(bar_axis: str, toward_axis: str) -> bool:
    """Os dois eixos precisam existir e ser de eixos DIFERENTES da placa."""
    return (bar_axis in AXES and toward_axis in AXES
            and bar_axis[-1] != toward_axis[-1])


@dataclass
class GeometryConfig:
    L: float = 150.0      # distância entre os sensores (barra a–b)
    R: float = 90.0       # raio da esfera medida (mm); a do gomos_r9.py tem 9 cm
    saved: bool = False   # False = valores de exemplo (ainda não salvos pelo usuário)
    # Eixos da PLACA (referencial do IMU), para posicionar a medida no mundo:
    bar_axis: str = "+X"      # sentido do sensor 1 (esquerda) para o sensor 2 (direita)
    toward_axis: str = "-Z"   # sentido para onde os sensores apontam (-Z = para baixo, placa deitada)
    # Calibração do ToF: valor somado a CADA leitura (h1 e h2), na mesma unidade delas.
    # Calculados por true_distance() a partir de uma altura H conhecida.
    tof_offset1: float = 0.0
    tof_offset2: float = 0.0


def config_path():
    """geometry_config.json na pasta de trabalho ou ao lado deste arquivo."""
    for folder in (os.getcwd(), APP_DIR):
        path = os.path.join(folder, CONFIG_NAME)
        if os.path.exists(path):
            return path
    return os.path.join(APP_DIR, CONFIG_NAME)


def load_config() -> GeometryConfig:
    path = config_path()
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        cfg = GeometryConfig(L=float(d["L"]), R=float(d["R"]), saved=True)
        ba, ta = d.get("bar_axis", cfg.bar_axis), d.get("toward_axis", cfg.toward_axis)
        if axes_ok(ba, ta):
            cfg.bar_axis, cfg.toward_axis = ba, ta
        old = float(d.get("tof_offset", 0.0))      # arquivo antigo: um offset só para os dois
        o1, o2 = float(d.get("tof_offset1", old)), float(d.get("tof_offset2", old))
        cfg.tof_offset1 = o1 if math.isfinite(o1) else 0.0
        cfg.tof_offset2 = o2 if math.isfinite(o2) else 0.0
        return cfg
    except (OSError, ValueError, KeyError, TypeError):
        return GeometryConfig()


def save_config(cfg: GeometryConfig) -> str:
    path = config_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"L": cfg.L, "R": cfg.R, "bar_axis": cfg.bar_axis,
                   "toward_axis": cfg.toward_axis, "tof_offset1": cfg.tof_offset1,
                   "tof_offset2": cfg.tof_offset2}, f, indent=2)
    return path


# ------------------------------------------------------------------- resultado
@dataclass
class GeometryResult:
    valid: bool = False
    reason: str = ""            # por que não é válido
    h1: float = math.nan
    h2: float = math.nan
    alpha_deg: float = math.nan
    H: float = math.nan
    Y: float = math.nan            # CD
    # pontos no referencial (x ao longo da estrutura, z em direção à superfície)
    c: tuple = field(default=None)        # C: onde o eixo do sensor 1 toca a superfície
    d: tuple = field(default=None)        # D: onde o eixo do sensor 2 toca a superfície
    h: tuple = field(default=None)        # M: ponto de CD sob o sensor RGB (x = ℓ/2)


def compute(h1: float, h2: float, L: float) -> GeometryResult:
    """h1 = sensor da esquerda, h2 = sensor da direita, L = ℓ (mesma unidade)."""
    res = GeometryResult(h1=float(h1), h2=float(h2))

    if not (math.isfinite(h1) and math.isfinite(h2)) or h1 <= 0 or h2 <= 0:
        res.reason = "leitura inválida (h <= 0)"
        return res
    if L <= 0:
        res.reason = "ℓ precisa ser positivo"
        return res

    p, q = L - h1, L - h2                    # CE e DE
    if p <= 0 or q <= 0:
        res.reason = "h >= ℓ: os eixos dos sensores se cruzam antes de tocar a superfície"
        return res
    CD = math.sqrt(p * p + q * q - p * q)
    beta = math.acos(max(-1.0, min(1.0, (2 * p - q) / (2 * CD))))
    EM = S3 * p * q / (p + q)

    res.valid = True
    res.alpha_deg = 60.0 - math.degrees(beta)
    res.H = SIN60 * L - EM
    res.Y = CD
    res.c = (COS60 * h1, SIN60 * h1)
    res.d = (L - COS60 * h2, SIN60 * h2)
    res.h = (L / 2.0, res.H)
    return res


# ------------------------------------------------------------------ calibração
def true_distance(H_known: float, L: float):
    """
    Calibração do ToF: qual leitura os DOIS sensores deveriam ter, se lessem o mesmo valor
    (α = 0), quando a altura é H_known. Com h1 = h2 = h:  p = q = ℓ − h,  EM = (√3/2)(ℓ − h)
    e  H = (√3/2)·h,  logo  h = 2H/√3. Cada sensor recebe o próprio offset: h − leitura_i.

    Retorna (h, "") ou (None, motivo).
    """
    if not (math.isfinite(H_known) and H_known > 0):
        return None, "a altura conhecida precisa ser positiva"
    h = H_known / SIN60
    if h >= L:
        return None, f"para esse ℓ, H precisa ser menor que {SIN60 * L:.1f}"
    return h, ""

"""
test_geometry.py — confere geometry.py contra uma simulação de raios.

    python test_geometry.py

Superfície plana (a reta tangente CD do texto) numa inclinação e distância quaisquer:
dispara os dois raios (60° da estrutura), calcula h1 e h2 exatos, passa por
geometry.compute() e compara α e H com a geometria verdadeira.
"""

import math
import random

import geometry as G

S60, C60 = math.sin(math.radians(60)), math.cos(math.radians(60))


def truth(L, alpha_deg, H):
    """Reta que passa por (L/2, H) com inclinação alpha. Retorna (h1, h2)."""
    t = (math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg)))
    n = (-t[1], t[0])                         # normal da reta
    P0 = (L / 2.0, H)

    def hit(p, d):                            # distância ao longo do raio até a reta
        den = n[0] * d[0] + n[1] * d[1]
        return ((P0[0] - p[0]) * n[0] + (P0[1] - p[1]) * n[1]) / den

    return hit((0.0, 0.0), (C60, S60)), hit((L, 0.0), (-C60, S60))


def main():
    rnd = random.Random(1)
    n = worst_a = worst_h = 0
    while n < 5000:
        L = rnd.uniform(60, 300)
        a = rnd.uniform(-45, 45)
        H = rnd.uniform(-0.2, 0.8) * L
        h1, h2 = truth(L, a, H)
        if not (0 < h1 < L and 0 < h2 < L):
            continue
        r = G.compute(h1, h2, L)
        assert r.valid, r.reason
        worst_a = max(worst_a, abs(r.alpha_deg - a))
        worst_h = max(worst_h, abs(r.H - H))
        n += 1
    print(f"{n} casos: erro máx. de α {worst_a:.2e} °, de H {worst_h:.2e}")
    assert worst_a < 1e-9 and worst_h < 1e-9

    # casos inválidos e sinal
    assert not G.compute(0, 50, 100).valid
    assert not G.compute(float("nan"), 50, 100).valid
    assert not G.compute(100, 50, 100).valid              # h >= ℓ
    assert G.compute(30, 50, 100).alpha_deg > 0 > G.compute(50, 30, 100).alpha_deg

    # calibração individual: com os dois sensores lendo o mesmo valor (α = 0), o h verdadeiro
    # sai de H, e cada sensor recebe o próprio offset (-bias_i)
    worst_cal = 0.0
    for _ in range(300):
        L = rnd.uniform(80, 300)
        H = rnd.uniform(0.05, 0.8) * L
        h1, h2 = truth(L, 0.0, H)
        b1, b2 = rnd.uniform(-8, 8), rnd.uniform(-8, 8)    # cada sensor com seu bias
        h, why = G.true_distance(H, L)
        assert h is not None, why
        worst_cal = max(worst_cal, abs(h - (h1 + b1) + b1), abs(h - (h2 + b2) + b2))
    print(f"calibração individual: erro máx. do offset {worst_cal:.2e}")
    assert worst_cal < 1e-9
    assert G.true_distance(-5, 100)[0] is None
    assert G.true_distance(1e6, 100)[0] is None
    print("OK")


if __name__ == "__main__":
    main()

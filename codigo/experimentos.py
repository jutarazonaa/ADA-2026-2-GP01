"""
experimentos.py — Validación experimental (sección 2 y entregable 2 del enunciado).

    python experimentos.py            # corre todo (~unos minutos en CPU)

Genera instancias sintéticas de tamaño creciente, mide tiempo real y número de
consultas de cada algoritmo, y contrasta contra la T(n) teórica.
Salidas: figuras/*.png  y  resultados.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import statistics as st
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from algoritmos import (RANURAS, Contador, backtracking_poda, busqueda_coordenadas,  # noqa: E402
                        costo_sh_teorico, espacio, fuerza_bruta, reparto_sh,
                        reparto_ucb1, reparto_uniforme, successive_halving)
from oraculo_sintetico import OraculoSintetico, generar_instancias  # noqa: E402

os.makedirs("figuras", exist_ok=True)
RES = {}
AZUL, NARANJA, VERDE, GRIS, ROJO = "#2563eb", "#ea580c", "#16a34a", "#6b7280", "#dc2626"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "font.size": 10})


def ops(k):
    return {r: k for r in RANURAS}


def ajuste(x, y):
    """Ajuste y ≈ a·x por mínimos cuadrados (sin intercepto) y su R²."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = float((x @ y) / (x @ x))
    r2 = 1 - float(((y - a * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return a, r2


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(f"figuras/{nombre}.png")
    plt.close()


# ═════════════════════════════════════════════════════════════════════
#  E1 · Backtracking con poda — T(|C|, n) = O(|C|·n)
# ═════════════════════════════════════════════════════════════════════
def e1_backtracking(rep=3):
    print("E1 backtracking")
    filas = []
    _I = generar_instancias(50, semilla=99)  # calentamiento (no se mide)
    _o = OraculoSintetico(_I, ops(3), semilla=99)
    backtracking_poda(Contador(_o), _o.opciones, _I)
    # (a) crece |C| (k = 2..6 opciones por ranura), n = 100
    for modo in ("peor_caso", "normal"):
        for k in (2, 3, 4, 5, 6):
            for s in range(rep):
                I = generar_instancias(100, semilla=s)
                o = OraculoSintetico(I, ops(k), semilla=s, modo=modo)
                c = Contador(o)
                gc.collect()  # que la recolección de basura no caiga dentro de la medición
                t0 = time.perf_counter()
                p, cfg, e = backtracking_poda(c, o.opciones, I)
                t = time.perf_counter() - t0
                filas.append(dict(serie="C", modo=modo, k=k, C=k ** 5, n=100, seg=t,
                                  pedidas=c.pedidas, hojas=e["hojas"], nodos=e["nodos"],
                                  podas=e["podas"], precision=p))
    # (b) crece n (25..800), |C| = 4^5 = 1024
    for modo in ("peor_caso", "normal"):
        for n in (25, 50, 100, 200, 400, 800):
            for s in range(rep):
                I = generar_instancias(n, semilla=s)
                o = OraculoSintetico(I, ops(4), semilla=s, modo=modo)
                c = Contador(o)
                gc.collect()  # que la recolección de basura no caiga dentro de la medición
                t0 = time.perf_counter()
                p, cfg, e = backtracking_poda(c, o.opciones, I)
                t = time.perf_counter() - t0
                filas.append(dict(serie="n", modo=modo, k=4, C=1024, n=n, seg=t,
                                  pedidas=c.pedidas, hojas=e["hojas"], nodos=e["nodos"],
                                  podas=e["podas"], precision=p))

    # (c) exactitud: backtracking vs fuerza bruta (k=4, n=100)
    exact = []
    for sin in (0.0, 1.0):
        for s in range(10):
            I = generar_instancias(100, semilla=100 + s)
            o = OraculoSintetico(I, ops(4), semilla=100 + s, sinergia=sin)
            cb = Contador(o)
            pb, _ = fuerza_bruta(cb, espacio(o.opciones), I)
            o2 = OraculoSintetico(I, ops(4), semilla=100 + s, sinergia=sin)
            ct = Contador(o2)
            pt, _, e = backtracking_poda(ct, o2.opciones, I)
            exact.append(dict(sinergia=sin, opt=pb, bt=pt, iguales=abs(pb - pt) < 1e-9,
                              pedidas_fb=cb.pedidas, pedidas_bt=ct.pedidas, hojas=e["hojas"]))

    # agregado
    def media(serie, modo, campo, clave_x):
        xs = sorted({f[clave_x] for f in filas if f["serie"] == serie})
        return xs, [st.mean(f[campo] for f in filas if f["serie"] == serie and f["modo"] == modo
                            and f[clave_x] == x) for x in xs]

    xC, tpc = media("C", "peor_caso", "seg", "C")
    _, qpc = media("C", "peor_caso", "pedidas", "C")
    _, tno = media("C", "normal", "seg", "C")
    _, qno = media("C", "normal", "pedidas", "C")
    _, hno = media("C", "normal", "hojas", "C")
    xn, tpn = media("n", "peor_caso", "seg", "n")
    _, qpn = media("n", "peor_caso", "pedidas", "n")
    _, tnn = media("n", "normal", "seg", "n")

    teo_C = [C * 100 + 5 * round(C ** .2) * 100 for C in xC]  # |C|·n + (Σk)·n
    teo_n = [1024 * n + 20 * n for n in xn]
    a1, r2C = ajuste(teo_C, tpc)
    a2, r2n = ajuste(teo_n, tpn)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(xC, tpc, "o-", color=ROJO, label="peor caso (sin independencia)")
    ax[0].loglog(xC, tno, "s-", color=AZUL, label="caso típico (con poda)")
    ax[0].loglog(xC, [a1 * t for t in teo_C], "--", color=GRIS, label=f"teórica a·|C|·n  (R²={r2C:.3f})")
    ax[0].set_xlabel("|C|  (n = 100)")
    ax[0].set_ylabel("tiempo (s)")
    ax[0].set_title("Backtracking: tiempo vs |C|")
    ax[0].legend(fontsize=8)
    ax[1].plot(xn, tpn, "o-", color=ROJO, label="peor caso")
    ax[1].plot(xn, tnn, "s-", color=AZUL, label="caso típico")
    ax[1].plot(xn, [a2 * t for t in teo_n], "--", color=GRIS, label=f"teórica a·|C|·n  (R²={r2n:.3f})")
    ax[1].set_xlabel("n  (|C| = 1024)")
    ax[1].set_ylabel("tiempo (s)")
    ax[1].set_title("Backtracking: tiempo vs n")
    ax[1].legend(fontsize=8)
    guardar("e1_backtracking_tiempo")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.loglog(xC, qpc, "o-", color=ROJO, label="consultas, peor caso")
    ax.loglog(xC, qno, "s-", color=AZUL, label="consultas, caso típico")
    ax.loglog(xC, teo_C, "--", color=GRIS, label="T = |C|·n + (Σk)·n")
    ax.set_xlabel("|C|  (n = 100)")
    ax.set_ylabel("consultas al modelo")
    ax.set_title("Efecto de la poda")
    ax.legend(fontsize=8)
    guardar("e1_backtracking_consultas")

    RES["e1"] = dict(
        tabla_C=[dict(C=C, n=100, T_teorica=tc, consultas_peor=q1, seg_peor=round(t1, 4),
                      ratio_seg_por_consulta_us=round(1e6 * t1 / q1, 2),
                      consultas_tipico=q2, hojas_tipico=h2, seg_tipico=round(t2, 4))
                 for C, tc, q1, t1, q2, h2, t2 in zip(xC, teo_C, qpc, tpc, qno, hno, tno)],
        tabla_n=[dict(n=n, C=1024, T_teorica=tc, consultas_peor=q, seg_peor=round(t, 4),
                      ratio_seg_por_consulta_us=round(1e6 * t / q, 2), seg_tipico=round(t2, 4))
                 for n, tc, q, t, t2 in zip(xn, teo_n, qpn, tpn, tnn)],
        r2_C=r2C, r2_n=r2n, exactitud=exact)
    print("  R² vs |C|:", round(r2C, 4), " R² vs n:", round(r2n, 4))


# ═════════════════════════════════════════════════════════════════════
#  E2 · Successive Halving — T = |C|·n0·log2|C|
# ═════════════════════════════════════════════════════════════════════
def e2_halving():
    print("E2 successive halving")
    filas = []
    for n0 in (1, 2, 4):
        for k in (2, 3, 4, 5, 6):
            C = k ** 5
            R = math.ceil(math.log2(C))
            nmax = n0 * 2 ** (R - 1)
            I = generar_instancias(nmax, semilla=k)
            o = OraculoSintetico(I, ops(k), semilla=k)
            c = Contador(o)
            gc.collect()  # que la recolección de basura no caiga dentro de la medición
            t0 = time.perf_counter()
            mejor, rondas = successive_halving(c, espacio(o.opciones), I, n0=n0)
            t = time.perf_counter() - t0
            cerr, disc, cache = costo_sh_teorico(C, n0)
            filas.append(dict(n0=n0, C=C, R=R, seg=t, pedidas=c.pedidas, nuevas=c.nuevas,
                              formula=cerr, suma_discreta=disc, suma_cache=cache,
                              precision_ganadora=o.precision_verdadera(mejor, I)))
    # caso del enunciado: |C| = 3840 (4·4·4·4·15), n0 = 2
    op = {"rol": 4, "estrategia": 4, "formato": 4, "estilo": 4, "cierre": 15}
    I = generar_instancias(2 * 2 ** 11, semilla=7)
    o = OraculoSintetico(I, op, semilla=7)
    c = Contador(o)
    successive_halving(c, espacio(op), I, n0=2)
    cerr, disc, cache = costo_sh_teorico(3840, 2)
    caso = dict(C=3840, n0=2, medidas=c.pedidas, nuevas=c.nuevas, formula=cerr,
                suma_discreta=disc, suma_cache=cache)
    # con el tope real n = 100 y el espacio del repo (32 768)
    I = generar_instancias(100, semilla=8)
    o = OraculoSintetico(I, ops(8), semilla=8)
    c = Contador(o)
    successive_halving(c, espacio(o.opciones), I, n0=1)
    caso_repo = dict(C=32768, n0=1, n=100, medidas=c.pedidas, nuevas=c.nuevas,
                     teoria=costo_sh_teorico(32768, 1, n=100))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for n0, col in zip((1, 2, 4), (AZUL, NARANJA, VERDE)):
        F = [f for f in filas if f["n0"] == n0]
        ax[0].loglog([f["C"] for f in F], [f["pedidas"] for f in F], "o", color=col, label=f"medido, n0={n0}")
        ax[0].loglog([f["C"] for f in F], [f["formula"] for f in F], "--", color=col, alpha=.7)
    ax[0].set_xlabel("|C|")
    ax[0].set_ylabel("consultas pedidas")
    ax[0].set_title("SH: consultas vs |C|·n0·⌈log2|C|⌉ (líneas)")
    ax[0].legend(fontsize=8)
    F = [f for f in filas if f["n0"] == 2]
    x = [f["C"] * math.log2(f["C"]) for f in F]
    a, r2 = ajuste(x, [f["seg"] for f in F])
    ax[1].plot(x, [f["seg"] for f in F], "o-", color=NARANJA, label="medido (n0=2)")
    ax[1].plot(x, [a * v for v in x], "--", color=GRIS, label=f"a·|C|log2|C|  (R²={r2:.3f})")
    ax[1].set_xlabel("|C|·log2|C|")
    ax[1].set_ylabel("tiempo (s)")
    ax[1].set_title("SH: tiempo vs |C| log |C|")
    ax[1].legend(fontsize=8)
    guardar("e2_halving")
    RES["e2"] = dict(tabla=filas, caso_enunciado=caso, caso_repo=caso_repo, r2=r2)
    print("  caso 3840:", caso)
    print("  caso repo:", caso_repo)


# ═════════════════════════════════════════════════════════════════════
#  E3 · Descenso de coordenadas — T = I·Σk·n0 ; óptimos locales
# ═════════════════════════════════════════════════════════════════════
def e3_coordenadas(rep=20):
    print("E3 coordenadas")
    # (a) costo vs k y vs n0
    costo = []
    for k in (2, 4, 6, 8):
        for n0 in (25, 50, 100, 200):
            I = generar_instancias(n0, semilla=k * 1000 + n0)
            o = OraculoSintetico(I, ops(k), semilla=k)
            c = Contador(o)
            gc.collect()  # que la recolección de basura no caiga dentro de la medición
            t0 = time.perf_counter()
            p, cfg, pas = busqueda_coordenadas(c, o.opciones, I, inicio="azar", semilla=1)
            costo.append(dict(k=k, n0=n0, pasadas=len(pas), pedidas=c.pedidas,
                              nuevas=c.nuevas, cota=n0 + len(pas) * 5 * (k - 1) * n0,
                              seg=time.perf_counter() - t0))
    # (b) ¿llega al óptimo global? (k=4, n=100) — monótono vs con sinergias
    calidad = []
    for sin in (0.0, 1.0):
        for s in range(rep):
            I = generar_instancias(100, semilla=500 + s)
            o = OraculoSintetico(I, ops(4), semilla=500 + s, sinergia=sin)
            opt, _ = fuerza_bruta(Contador(o), espacio(o.opciones), I)
            for inicio in (None, "azar"):
                o2 = OraculoSintetico(I, ops(4), semilla=500 + s, sinergia=sin)
                c = Contador(o2)
                p, _, pas = busqueda_coordenadas(c, o2.opciones, I, inicio=inicio, semilla=s)
                calidad.append(dict(sinergia=sin, inicio=inicio or "vacio", opt=opt, p=p,
                                    razon=p / opt if opt else 1, global_=abs(p - opt) < 1e-9,
                                    pedidas=c.nuevas, pasadas=len(pas)))
    # (c) meseta del todo-o-nada: n0 pequeño desde un arranque al azar
    meseta = []
    for n0 in (5, 10, 25, 50, 100):
        llegadas = []
        for s in range(rep):
            I = generar_instancias(n0, semilla=900 + s)
            V = generar_instancias(1000, semilla=7, desde_id=10 ** 6)
            o = OraculoSintetico(I + V, ops(8), semilla=900 + s)
            c = Contador(o)
            p, cfg, _ = busqueda_coordenadas(c, o.opciones, I, inicio="azar", semilla=s)
            llegadas.append(o.precision_verdadera(cfg, V) / o.precision_verdadera(o.config_limpia(), V))
        meseta.append(dict(n0=n0, razon_media=st.mean(llegadas),
                           exito=sum(x > .999 for x in llegadas) / rep))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, col in zip((2, 4, 6, 8), (GRIS, AZUL, NARANJA, VERDE)):
        F = [f for f in costo if f["k"] == k]
        ax[0].plot([f["n0"] for f in F], [f["nuevas"] for f in F], "o-", color=col, label=f"k={k}")
    ax[0].set_xlabel("n0 (instancias por evaluación)")
    ax[0].set_ylabel("consultas nuevas")
    ax[0].set_title("Coordenadas: costo lineal en n0 y en k")
    ax[0].legend(fontsize=8)
    ax[1].plot([m["n0"] for m in meseta], [m["exito"] for m in meseta], "o-", color=AZUL,
               label="llega a la config limpia")
    ax[1].plot([m["n0"] for m in meseta], [m["razon_media"] for m in meseta], "s--", color=NARANJA,
               label="precisión / techo (validación)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("n0")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Meseta del todo-o-nada (k=8, arranque al azar)")
    ax[1].legend(fontsize=8)
    guardar("e3_coordenadas")

    resumen = {}
    for sin in (0.0, 1.0):
        for ini in ("vacio", "azar"):
            F = [f for f in calidad if f["sinergia"] == sin and f["inicio"] == ini]
            resumen[f"sinergia={sin},inicio={ini}"] = dict(
                optimo_global=sum(f["global_"] for f in F) / len(F),
                razon_media=st.mean(f["razon"] for f in F),
                razon_min=min(f["razon"] for f in F),
                consultas_media=st.mean(f["pedidas"] for f in F))
    RES["e3"] = dict(costo=costo, calidad=resumen, meseta=meseta)
    print("  ", json.dumps(resumen, indent=1))


# ═════════════════════════════════════════════════════════════════════
#  E4 · Reparto del presupuesto B: uniforme vs UCB1 vs SH
# ═════════════════════════════════════════════════════════════════════
def e4_presupuesto(rep=10):
    print("E4 presupuesto")
    k, n = 4, 100
    multiplos = (1, 2, 4, 8, 16, 32)
    tabla = {m: {"uniforme": [], "ucb1": [], "sh": []} for m in multiplos}
    for s in range(rep):
        I = generar_instancias(n, semilla=300 + s)
        V = generar_instancias(1500, semilla=301 + s, desde_id=10 ** 6)
        o = OraculoSintetico(I + V, ops(k), semilla=300 + s)
        C = espacio(o.opciones)
        techo = o.precision_verdadera(o.config_limpia(), V)  # óptimo (modelo monótono)
        for m in multiplos:
            B = m * len(C)
            for nombre, f in (("uniforme", reparto_uniforme), ("ucb1", reparto_ucb1), ("sh", reparto_sh)):
                o2 = OraculoSintetico(I + V, ops(k), semilla=300 + s)
                cfg, info = f(Contador(o2), C, I, B, semilla=s)
                tabla[m][nombre].append(o2.precision_verdadera(cfg, V) / techo)
    filas = [dict(B=m * 1024, m=m, **{a: round(st.mean(v), 3) for a, v in tabla[m].items()})
             for m in multiplos]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for a, col, lab in (("uniforme", GRIS, "uniforme (m = B/|C|)"), ("ucb1", AZUL, "adaptativo UCB1"),
                        ("sh", NARANJA, "adaptativo SH")):
        ax.plot([f["B"] for f in filas], [f[a] for f in filas], "o-", color=col, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("presupuesto B (consultas),  |C| = 1024")
    ax.set_ylabel("precisión elegida / techo")
    ax.set_ylim(0, 1.05)
    ax.set_title("Mismo presupuesto, distinto reparto")
    ax.legend(fontsize=8)
    guardar("e4_presupuesto")
    RES["e4"] = dict(tabla=filas, repeticiones=rep)
    print("  ", filas)


# ═════════════════════════════════════════════════════════════════════
#  E5 · Comparación en el espacio del repositorio (8^5 = 32 768, n = 100)
# ═════════════════════════════════════════════════════════════════════
def e5_comparacion(sinergias=(0.0, 0.6)):
    print("E5 comparación final")
    RES["e5"] = []
    for sin in sinergias:
        _e5(sin)


def _e5(sin):
    I = generar_instancias(100, semilla=42)
    V = generar_instancias(1000, semilla=43, desde_id=10 ** 6)
    filas = []

    def correr(nombre, f):
        o = OraculoSintetico(I + V, ops(8), semilla=42, sinergia=sin)
        c = Contador(o)
        gc.collect()  # que la recolección de basura no caiga dentro de la medición
        t0 = time.perf_counter()
        cfg = f(c, o)
        t = time.perf_counter() - t0
        filas.append(dict(sinergia=sin, algoritmo=nombre, consultas_pedidas=c.pedidas, consultas_nuevas=c.nuevas,
                          seg=round(t, 3), prec_busqueda=o.precision_verdadera(cfg, I),
                          prec_validacion=round(o.precision_verdadera(cfg, V), 3)))

    correr("Fuerza bruta (referencia)", lambda c, o: fuerza_bruta(c, espacio(o.opciones), I)[1])
    correr("Backtracking con poda", lambda c, o: backtracking_poda(c, o.opciones, I)[1])
    correr("Successive Halving (n0=1)", lambda c, o: successive_halving(c, espacio(o.opciones), I, n0=1)[0])
    correr("Coordenadas (desde vacío)", lambda c, o: busqueda_coordenadas(c, o.opciones, I)[1])
    correr("Coordenadas (al azar)", lambda c, o: busqueda_coordenadas(c, o.opciones, I, inicio="azar", semilla=3)[1])
    correr("UCB1 (B=65 536)", lambda c, o: reparto_ucb1(c, espacio(o.opciones), I, 65536)[0])
    correr("Uniforme (B=65 536)", lambda c, o: reparto_uniforme(c, espacio(o.opciones), I, 65536)[0])
    correr("Búsqueda aleatoria (100 configs, ejemplo del repo)",
           lambda c, o: max(random.Random(0).sample(espacio(o.opciones), 100),
                            key=lambda cf: c.evaluar(cf, I).precision))
    RES["e5"] += filas
    for f in filas:
        print("  ", f)


if __name__ == "__main__":
    t = time.time()
    e1_backtracking()
    e2_halving()
    e3_coordenadas()
    e4_presupuesto()
    e5_comparacion()
    RES["segundos_totales"] = round(time.time() - t, 1)
    json.dump(RES, open("resultados.json", "w"), indent=1, default=str)
    print("listo en", RES["segundos_totales"], "s")

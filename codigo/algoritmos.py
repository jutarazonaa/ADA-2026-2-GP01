"""
algoritmos.py — Búsqueda de la configuración de prompt óptima bajo presupuesto.

Proyecto semestral de Análisis y Diseño de Algoritmos (UNAL, 2026-2).

Todos los algoritmos hablan con el oráculo SOLO a través de la interfaz del
repositorio del curso:

    r = oraculo.evaluar(config, instancias, semilla)   # r.precision, r.trazas, r.n

así que funcionan igual con el oráculo real (GPU, Colab) y con el oráculo
sintético de `oraculo_sintetico.py` (CPU, para los experimentos de tiempo).

La unidad de costo es la CONSULTA: una pareja (configuración, instancia) que
el modelo tiene que generar. `Contador` envuelve al oráculo y cuenta:

    pedidas  — parejas pedidas (lo que cuenta la fórmula teórica T),
    nuevas   — parejas que no estaban en caché (lo que de verdad paga la GPU).

Algoritmos:
    1. backtracking_poda      — exacto (bajo monotonía), cota superior optimista
    2. successive_halving     — divide y vencerás por rondas
    3. busqueda_coordenadas   — búsqueda local por descenso de coordenadas
    4. reparto_uniforme / reparto_ucb1 — comparación del reparto del presupuesto B
    (+) fuerza_bruta          — referencia O(|C|·n) para validar a los demás
"""

from __future__ import annotations

import itertools
import math
import random
import time

RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]


# ─────────────────────────────────────────────────────────────────────
#  Utilidades
# ─────────────────────────────────────────────────────────────────────


def clave(config):
    """Clave hashable de una config (dict) — independiente del orden."""
    return tuple(sorted(config.items()))


def espacio(opciones, temperaturas=(0.0,), ranuras=RANURAS):
    """Producto cartesiano. `opciones[r]` = número de opciones de la ranura r.

    |C| = (Π_r k_r) · |temperaturas|.  Con k_r = 8 y 1 temperatura: 32 768.
    """
    rangos = [range(opciones[r]) for r in ranuras]
    return [
        dict(zip(ranuras, combo), temperatura=t)
        for *combo, t in itertools.product(*rangos, temperaturas)
    ]


class Contador:
    """Envoltorio del oráculo que cuenta consultas y guarda el historial.

    Funciona con el oráculo real (mira su caché con la misma clave que usa
    `oraculo.evaluar`) y con el sintético (que expone `ya_calculado`).
    """

    def __init__(self, oraculo, semilla=1):
        self.o = oraculo
        self.semilla = semilla
        self.pedidas = 0
        self.nuevas = 0
        self.evaluaciones = 0  # llamadas a evaluar (una config sobre un lote)
        self.historial = []  # precisión de cada evaluación, para `curva`
        self._vistas = set()  # (config, id) ya pagadas en ESTA corrida

    def _es_nueva(self, config, x):
        if hasattr(self.o, "ya_calculado"):  # oráculo sintético
            return not self.o.ya_calculado(config, x, self.semilla)
        if hasattr(self.o, "cache"):  # oráculo real del curso
            from oraculo import _id_config  # noqa: WPS433 (solo existe en Colab)

            k = f"{self.o.nombre_modelo}|{_id_config(config)}|{x['id']}|{self.semilla}"
            return k not in self.o.cache
        return (clave(config), x["id"]) not in self._vistas

    def evaluar(self, config, instancias):
        nuevas = sum(1 for x in instancias if self._es_nueva(config, x))
        r = self.o.evaluar(config, instancias, semilla=self.semilla)
        for x in instancias:
            self._vistas.add((clave(config), x["id"]))
        self.pedidas += len(instancias)
        self.nuevas += nuevas
        self.evaluaciones += 1
        self.historial.append(r.precision)
        return r

    def aciertos(self, config, instancias):
        """Conjunto de ids que la config acierta (todo-o-nada por instancia)."""
        r = self.evaluar(config, instancias)
        fallos = {t["id"] for t in r.trazas}
        return {x["id"] for x in instancias} - fallos, r.precision

    def resumen(self):
        return {"pedidas": self.pedidas, "nuevas": self.nuevas,
                "evaluaciones": self.evaluaciones}


# ─────────────────────────────────────────────────────────────────────
#  0. Fuerza bruta — referencia exacta, T = |C| · n
# ─────────────────────────────────────────────────────────────────────


def fuerza_bruta(cont, configs, instancias):
    """Evalúa TODAS las configs en TODAS las instancias. T(|C|, n) = |C|·n."""
    mejor = (-1.0, None)
    for c in configs:
        p = cont.evaluar(c, instancias).precision
        if p > mejor[0]:
            mejor = (p, c)
    return mejor


# ─────────────────────────────────────────────────────────────────────
#  1. Backtracking con poda por cota superior
# ─────────────────────────────────────────────────────────────────────


def backtracking_poda(cont, opciones, instancias, temperatura=0.0,
                      ranuras=RANURAS, max_hojas=None, holgura=0):
    """Backtracking sobre el árbol de las 5 ranuras con poda por cota superior.

    Paso A (preprocesamiento). Para cada ranura r y opción o se evalúa la
    config que SOLO trae esa ranura ({r: o}; el oráculo del curso no pega las
    ranuras ausentes). Se obtiene A[r][o] = instancias que se aciertan con esa
    única instrucción. Costo: (Σ_r k_r) · n consultas.

    Hipótesis de monotonía: agregar una instrucción nunca hace pasar una
    instancia que ya fallaba con una sola de ellas. Bajo esa hipótesis
        aciertos(c) ⊆ ∩_r A[r][c_r]
    y para un nodo parcial (ranuras 1..ℓ fijas)
        UB(nodo) = | ∩_{r≤ℓ} A[r][c_r]  ∩  ∩_{r>ℓ} ∪_o A[r][o] |
    es una cota superior optimista (admisible) del número de aciertos de
    cualquier hoja debajo del nodo. Si UB ≤ mejor + holgura… se poda.

    Paso B (búsqueda en profundidad). Las opciones de cada ranura se recorren
    de mayor a menor |A[r][o]| para encontrar pronto una buena incumbente.
    En cada hoja no podada se consulta la config completa sobre las n
    instancias (n consultas).

    Peor caso (la cota nunca poda, p. ej. cuando las instrucciones solo
    hacen daño combinadas y no por separado): se visitan todas las hojas,
        T(|C|, n) = (Σ k_r)·n + |C|·n = O(|C|·n).

    `max_hojas` corta la búsqueda (útil con GPU real); `holgura` > 0 vuelve
    la poda más agresiva (deja de ser exacta) y < 0 más conservadora.
    """
    t0 = time.perf_counter()
    n = len(instancias)
    idx = {x["id"]: i for i, x in enumerate(instancias)}

    def a_bits(ids):
        b = 0
        for i in ids:
            b |= 1 << idx[i]
        return b

    # Paso A — conjuntos de aciertos por instrucción suelta (bitsets de n bits)
    A = {}
    for r in ranuras:
        A[r] = []
        for o in range(opciones[r]):
            ids, _ = cont.aciertos({r: o, "temperatura": temperatura}, instancias)
            A[r].append(a_bits(ids))
    orden = {r: sorted(range(opciones[r]), key=lambda o: -A[r][o].bit_count())
             for r in ranuras}
    # sufijo[ℓ] = ∩_{r ≥ ℓ} ∪_o A[r][o]   (lo mejor que pueden dar las libres)
    todos = (1 << n) - 1
    sufijo = [todos] * (len(ranuras) + 1)
    for l in range(len(ranuras) - 1, -1, -1):
        union = 0
        for b in A[ranuras[l]]:
            union |= b
        sufijo[l] = sufijo[l + 1] & union

    est = {"nodos": 0, "podas": 0, "hojas": 0}
    mejor = {"aciertos": -1, "config": None}
    parar = [False]

    def dfs(l, parcial, inter):
        if parar[0]:
            return
        est["nodos"] += 1
        ub = (inter & sufijo[l]).bit_count()
        if ub <= mejor["aciertos"] + holgura:
            est["podas"] += 1
            return
        if l == len(ranuras):
            config = dict(parcial, temperatura=temperatura)
            p = cont.evaluar(config, instancias).precision
            est["hojas"] += 1
            k = round(p * n)
            if k > mejor["aciertos"]:
                mejor.update(aciertos=k, config=config)
            if max_hojas and est["hojas"] >= max_hojas:
                parar[0] = True
            return
        r = ranuras[l]
        for o in orden[r]:
            parcial[r] = o
            dfs(l + 1, parcial, inter & A[r][o])
            del parcial[r]

    dfs(0, {}, todos)
    est["segundos"] = time.perf_counter() - t0
    est["configs_totales"] = math.prod(opciones[r] for r in ranuras)
    return mejor["aciertos"] / n, mejor["config"], est


# ─────────────────────────────────────────────────────────────────────
#  2. Successive Halving — divide y vencerás por rondas
# ─────────────────────────────────────────────────────────────────────


def successive_halving(cont, configs, instancias, n0=2, eta=2, semilla=0,
                       regla=0, opciones=None):
    """Ronda r: se evalúan |C_r| = ⌈|C|/η^r⌉ sobrevivientes con n_r = n0·η^r
    instancias (las PRIMERAS n_r de un orden fijo, para que la ronda r+1
    reuse el caché de la ronda r) y se queda la mejor 1/η.

    Fórmula del enunciado (sin tope de n y |C| potencia de 2):
        T = Σ_{r=0}^{R-1} (|C|/2^r)(n0·2^r) = |C|·n0·R,   R = log2|C|.
    Si n_r supera n se usa n (tope): las rondas finales cuestan menos.
    Con caché, lo que paga la GPU en la ronda r ≥ 1 es solo n_r − n_{r−1}
    por sobreviviente.

    Sustentación individual (Variante 1), parámetro `regla`:
      0  versión entregada (sin cambios).
      1  al salir de la última ronda se prueba cambiar el índice de UNA
         ranura de la ganadora; si la precisión sobre todas las instancias
         sube se acepta, y se sigue hasta que ningún cambio suba.
         `opciones[r]` = índices a probar en la ranura r (por defecto 0..7).
      2  la última ronda conserva las DOS mejores y devuelve la mejor de esas
         dos medida sobre todas las instancias.
      3  las configuraciones se parten en dos listas, la eliminación corre en
         cada lista y se devuelve la de mayor precisión (sobre todas).
    Devuelve (config ganadora, rondas). La precisión de la ganadora sobre
    todas las instancias queda en rondas[-1]["precision_final"].
    """
    if regla == 3:
        mitad = len(configs) // 2
        finalistas, rondas = [], []
        for lista in (configs[:mitad], configs[mitad:]):
            c, rr = successive_halving(cont, lista, instancias, n0, eta, semilla)
            finalistas.append(c)
            rondas += rr
        mejor = max(finalistas, key=lambda c: cont.evaluar(c, instancias).precision)
        rondas.append({"final": "regla 3", "precision_final":
                       cont.evaluar(mejor, instancias).precision})
        return mejor, rondas

    orden = list(instancias)
    if semilla is not None:              # semilla=None: orden original
        random.Random(semilla).shuffle(orden)
    vivos = list(configs)
    rondas = []
    r = 0
    while len(vivos) > 1:
        if regla == 2 and len(vivos) == 2:     # regla 2: no se elimina la final
            break
        nr = min(n0 * eta ** r, len(orden))
        lote = orden[:nr]
        puntajes = [(cont.evaluar(c, lote).precision, i, c) for i, c in enumerate(vivos)]
        puntajes.sort(key=lambda t: (-t[0], t[1]))
        rondas.append({"ronda": r, "candidatos": len(vivos), "n_r": nr,
                       "mejor": puntajes[0][0]})
        quedan = max(1, math.ceil(len(vivos) / eta))
        if regla == 2:
            quedan = max(2, quedan)
        vivos = [c for _, _, c in puntajes[:quedan]]
        r += 1

    if regla == 2 and len(vivos) == 2:
        vivos = [max(vivos, key=lambda c: cont.evaluar(c, instancias).precision)]
    mejor = vivos[0]
    p_mejor = cont.evaluar(mejor, instancias).precision

    if regla == 1:
        opciones = opciones or {k: range(8) for k in RANURAS}
        subio = True
        while subio:
            subio = False
            for k in RANURAS:
                for o in opciones[k]:
                    if o == mejor[k]:
                        continue
                    vecina = dict(mejor, **{k: o})
                    p = cont.evaluar(vecina, instancias).precision
                    if p > p_mejor:
                        mejor, p_mejor, subio = vecina, p, True
    rondas.append({"final": f"regla {regla}", "precision_final": p_mejor})
    return mejor, rondas


def costo_sh_teorico(C, n0, eta=2, n=None):
    """Costo (consultas pedidas) de SH contado ronda por ronda, exacto.

    Devuelve (formula_cerrada, suma_discreta, suma_con_cache).
      formula_cerrada = |C|·n0·⌈log_η |C|⌉  (la del enunciado)
      suma_discreta   = Σ_r ⌈|C|/η^r⌉ · min(n0 η^r, n)
      suma_con_cache  = Σ_r ⌈|C|/η^r⌉ · (n_r − n_{r−1})
    """
    R = math.ceil(math.log(C, eta)) if C > 1 else 0
    cerrada = C * n0 * R
    vivos, r, disc, cache, prev = C, 0, 0, 0, 0
    while vivos > 1:
        nr = n0 * eta ** r
        if n is not None:
            nr = min(nr, n)
        disc += vivos * nr
        cache += vivos * (nr - prev)
        prev = nr
        vivos = math.ceil(vivos / eta)
        r += 1
    return cerrada, disc, cache


# ─────────────────────────────────────────────────────────────────────
#  3. Búsqueda local por descenso de coordenadas
# ─────────────────────────────────────────────────────────────────────


def busqueda_coordenadas(cont, opciones, instancias, inicio=None,
                         max_iter=10, temperatura=0.0, ranuras=RANURAS,
                         semilla=0):
    """Fija 4 ranuras, prueba todas las opciones de la quinta, se queda con la
    mejor (en empate conserva la actual) y pasa a la siguiente ranura. Una
    PASADA recorre las 5 ranuras; para cuando una pasada no cambia nada
    (óptimo local respecto a vecindad de 1 ranura) o tras `max_iter` pasadas.

    `inicio=None` arranca de la config VACÍA (ninguna ranura) y la primera
    pasada agrega las ranuras de a una: eso es exactamente el algoritmo
    voraz de Cobertura Máxima en la reducción del informe (cota 1 − 1/e
    cuando la función objetivo es submodular monótona).
    `inicio="azar"` arranca de una config aleatoria.

    Costo por pasada: Σ_r k_r evaluaciones (la actual se repite y sale del
    caché) de n0 = len(instancias) consultas:
        T(n0) = I · Σ_r k_r · n0 = O(I · d · k_max · n0).
    """
    rng = random.Random(semilla)
    if inicio == "azar":
        actual = {r: rng.randrange(opciones[r]) for r in ranuras}
    elif inicio is None:
        actual = {}
    else:
        actual = {r: inicio[r] for r in ranuras if r in inicio}
    actual["temperatura"] = temperatura
    p_actual = cont.evaluar(actual, instancias).precision
    pasadas = []
    for it in range(max_iter):
        cambio = False
        for r in ranuras:
            # ranura vacía (arranque voraz): se llena sí o sí con la mejor opción
            mejor_o, mejor_p = (actual[r], p_actual) if r in actual else (None, -1.0)
            for o in range(opciones[r]):
                if o == actual.get(r):
                    continue
                cand = dict(actual)
                cand[r] = o
                p = cont.evaluar(cand, instancias).precision
                if p > mejor_p:  # empate → se conserva la actual (o la de menor índice)
                    mejor_o, mejor_p = o, p
            if mejor_o is not None and mejor_o != actual.get(r):
                actual[r] = mejor_o
                p_actual = mejor_p
                cambio = True
        pasadas.append({"pasada": it + 1, "precision": p_actual,
                        "config": dict(actual)})
        if not cambio:
            break
    return p_actual, actual, pasadas


# ─────────────────────────────────────────────────────────────────────
#  4. Reparto del presupuesto B: uniforme vs adaptativo (UCB1)
# ─────────────────────────────────────────────────────────────────────


def reparto_uniforme(cont, configs, instancias, B, semilla=0):
    """m = ⌊B/|C|⌋ instancias por config (las mismas m para todas).
    T(|C|, m) = |C|·m ≤ B.  Devuelve la config de mayor precisión observada."""
    m = B // len(configs)
    if m == 0:
        raise ValueError("B < |C|: el reparto uniforme no alcanza ni 1 consulta por config")
    orden = list(instancias)
    random.Random(semilla).shuffle(orden)
    lote = orden[:m]
    mejor = max(((cont.evaluar(c, lote).precision, -i, c)
                 for i, c in enumerate(configs)), key=lambda t: (t[0], t[1]))
    return mejor[2], {"m": m, "gastado": m * len(configs)}


def reparto_ucb1(cont, configs, instancias, B, lote=1, c_exp=2.0, semilla=0):
    """Bandido multi-brazo UCB1 (Auer, Cesa-Bianchi y Fischer, 2002).

    Cada brazo es una config; tirar del brazo a = consultarla en sus próximas
    `lote` instancias (orden fijo y común, sin reemplazo — con el oráculo real
    conviene lote≥8 para aprovechar el batch de la GPU). Recompensa = fracción
    de aciertos. Se elige el brazo que maximiza
        μ̂_a + sqrt(c · ln t / N_a).
    Al agotar B se devuelve la config de mayor media entre las más medidas
    (≥ la mitad de las tiradas del brazo más tirado), para no premiar ruido.
    Costo: exactamente B consultas (± un lote).
    """
    import numpy as np

    orden = list(instancias)
    random.Random(semilla).shuffle(orden)
    K = len(configs)
    N = np.zeros(K)  # tiradas
    S = np.zeros(K)  # suma de recompensas
    usado = np.zeros(K, dtype=int)  # instancias consumidas por brazo
    gastado, t = 0, 0

    def tirar(a):
        nonlocal gastado, t
        lote_a = orden[usado[a]:usado[a] + lote]
        p = cont.evaluar(configs[a], lote_a).precision
        usado[a] += len(lote_a)
        N[a] += 1
        S[a] += p
        gastado += len(lote_a)
        t += 1

    for a in range(K):  # inicialización: una tirada por brazo
        if gastado + lote > B:
            break
        tirar(a)
    while gastado + lote <= B:
        with np.errstate(divide="ignore", invalid="ignore"):
            ucb = np.where(N > 0, S / np.maximum(N, 1)
                           + np.sqrt(c_exp * math.log(max(t, 1)) / np.maximum(N, 1)), np.inf)
        ucb[usado >= len(orden)] = -np.inf  # brazo sin instancias nuevas
        a = int(np.argmax(ucb))
        if ucb[a] == -np.inf:
            break
        tirar(a)
    medidos = np.flatnonzero(N)
    tope = N[medidos].max()
    elegibles = [a for a in medidos if N[a] * 2 >= tope]
    a_star = max(elegibles, key=lambda a: (S[a] / N[a], N[a]))
    return configs[a_star], {"gastado": gastado, "tiradas_max": int(tope),
                             "brazos_medidos": len(medidos)}


def reparto_sh(cont, configs, instancias, B, eta=2, semilla=0):
    """Successive Halving con el presupuesto B fijo (Karnin et al., 2013):
    R = ⌈log2 |C|⌉ rondas y B/R consultas por ronda, repartidas en partes
    iguales entre los sobrevivientes."""
    orden = list(instancias)
    random.Random(semilla).shuffle(orden)
    vivos = list(configs)
    R = max(1, math.ceil(math.log(len(vivos), eta)))
    gastado = 0
    while len(vivos) > 1:
        nr = max(1, min(len(orden), (B // R) // len(vivos)))
        lote = orden[:nr]
        puntajes = sorted(((cont.evaluar(c, lote).precision, -i, c)
                           for i, c in enumerate(vivos)), key=lambda t: (-t[0], -t[1]))
        gastado += nr * len(vivos)
        vivos = [c for _, _, c in puntajes[:max(1, math.ceil(len(vivos) / eta))]]
    return vivos[0], {"gastado": gastado, "rondas": R}

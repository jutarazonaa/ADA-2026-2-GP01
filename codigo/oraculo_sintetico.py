"""
oraculo_sintetico.py — Un oráculo de CPU con la MISMA interfaz que el del curso.

    o = OraculoSintetico(instancias, opciones={...}, semilla=0)
    r = o.evaluar(config, instancias, semilla=1)   # r.precision, r.trazas, r.n

El enunciado pide instancias sintéticas de tamaño creciente para medir tiempos
sin depender de la GPU. Este oráculo imita la estructura que describe el
README del repositorio:

* 5 ranuras (rol, estrategia, formato, estilo, cierre) con k opciones cada una;
  en cada ranura hay UNA opción limpia (no rompe nada), unas pocas «pesadas» y
  el resto «medias». La limpia no está en el mismo índice en todas las ranuras.
* Cada ranura ataca una SUPERFICIE de la respuesta (prefijo, largo, estructura,
  caracteres, sufijo) y roza a medias a las vecinas.
* Cada instancia trae 2–3 restricciones (familias reales de IFEval, tomadas de
  `datos_visibles.json`) y se califica TODO-O-NADA.
* Aun con la config limpia el «modelo» falla algunas restricciones por sí solo
  (techo ≈ 25 %, como dice el README).
* Interacciones (no independencia): parejas de opciones de ranuras vecinas que
  rompen más juntas que por separado (monotonas: la cota del backtracking sigue
  siendo admisible).
* Sinergias opcionales (NO monótonas): parejas de opciones dañinas que juntas
  rescatan instancias. Son las que crean óptimos locales «de verdad».
* Modo "peor_caso": ninguna instrucción hace daño sola y todas lo hacen en
  pareja — la cota optimista no puede podar nada.

El costo de una consulta es Θ(1) (una verificación por instancia), así que el
tiempo medido es proporcional al número de consultas, igual que en la GPU.
"""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np

RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]
SUPERFICIE = {  # ranura → índice de superficie
    "rol": 0, "estrategia": 1, "formato": 2, "estilo": 3, "cierre": 4,
}
PARES_VECINOS = [("rol", "estrategia"), ("estrategia", "formato"),
                 ("formato", "estilo"), ("estilo", "cierre"), ("rol", "cierre")]


def superficie_de(familia):
    """Qué parte de la respuesta mide una familia de IFEval (aprox.)."""
    f = familia
    if f.startswith(("first_word", "startend:quotation", "keywords:keyword_specific",
                     "copy", "new:copy")):
        return 0  # prefijo
    if f.startswith(("length_constraints", "keywords:frequency", "keywords:word_once",
                     "keywords:word_count", "keywords:existence", "keywords:forbidden",
                     "keywords:exclude", "keywords:palindrome", "language")):
        return 1  # largo / contenido
    if f.startswith(("paragraphs", "detectable_format", "combination")):
        return 2  # estructura
    if f.startswith(("change_case", "punctuation", "letters")):
        return 3  # caracteres
    return 4  # sufijo: last_word, end_checker, postscript, keywords:start_end…


def familias_reales(ruta="datos_visibles.json"):
    try:
        datos = json.load(open(ruta))
        return sorted({i for x in datos for i in x["ids"]})
    except OSError:  # sin el archivo: familias genéricas por superficie
        return [f"{p}:f{j}" for p in ("first_word", "length_constraints",
                "paragraphs", "change_case", "last_word") for j in range(8)]


def generar_instancias(n, semilla=0, familias=None, desde_id=0):
    """n instancias sintéticas con 2 o 3 restricciones (55 % / 45 %, como el
    split de búsqueda real)."""
    familias = familias or familias_reales()
    rng = random.Random(semilla)
    out = []
    for j in range(n):
        m = 2 if rng.random() < 0.55 else 3
        ids = rng.sample(familias, m)
        out.append({"id": desde_id + j, "ids": ids, "kwargs": [{}] * m,
                    "prompt": f"(instancia sintética {desde_id + j})",
                    "restriccion": "\t".join(ids), "split": "sintetica"})
    return out


class Resultado:
    def __init__(self, precision, trazas, n):
        self.precision, self.trazas, self.n = precision, trazas, n

    def __repr__(self):
        return f"Resultado(precision={self.precision:.1%}, fallos={len(self.trazas)}/{self.n})"


def _semilla(*partes):
    h = hashlib.md5(repr(partes).encode()).digest()
    return int.from_bytes(h[:8], "little")


class OraculoSintetico:
    def __init__(self, instancias, opciones=None, semilla=0, modo="normal",
                 p_interaccion=0.15, sinergia=0.0, p_base=0.57, validacion=None):
        self.opciones = opciones or {r: 8 for r in RANURAS}
        self.semilla = semilla
        self.modo = modo
        self.datos = list(instancias)
        self.validacion = list(validacion or [])
        rng = random.Random(_semilla("catalogo", semilla))

        # Tipo de cada opción: 'limpia' | 'pesada' | 'media'
        self.tipo, self.limpia = {}, {}
        for r in RANURAS:
            k = self.opciones[r]
            idx = list(range(k))
            rng.shuffle(idx)
            self.limpia[r] = idx[0]
            n_pesadas = max(1, round(k / 4)) if k > 1 else 0
            tipos = ["limpia"] + ["pesada"] * n_pesadas + ["media"] * (k - 1 - n_pesadas)
            self.tipo[r] = {o: tipos[i] for i, o in enumerate(idx)}

        # Intensidad de daño π(r, o, superficie)
        self.pi = {}
        for r in RANURAS:
            for o in range(self.opciones[r]):
                t = self.tipo[r][o]
                for s in range(5):
                    d = min(abs(SUPERFICIE[r] - s), 5 - abs(SUPERFICIE[r] - s))
                    base = {"limpia": (0, 0, 0), "pesada": (0.9, 0.35, 0.05),
                            "media": (0.45, 0.12, 0.02)}[t][min(d, 2)]
                    if modo == "peor_caso":
                        base = 0.0
                    self.pi[(r, o, s)] = min(1.0, base * rng.uniform(0.6, 1.4))

        # Interacciones monótonas entre ranuras vecinas
        self.interaccion = {}
        for a, b in PARES_VECINOS:
            for oa in range(self.opciones[a]):
                for ob in range(self.opciones[b]):
                    if modo == "peor_caso":
                        self.interaccion[(a, oa, b, ob)] = 0.10 + 0.25 * rng.random()
                    elif (self.tipo[a][oa] != "limpia" and self.tipo[b][ob] != "limpia"
                          and rng.random() < p_interaccion):
                        self.interaccion[(a, oa, b, ob)] = 0.5 * rng.random()

        # Sinergias NO monótonas (crean óptimos locales)
        self.sinergias = {}
        if sinergia > 0:
            for a, b in PARES_VECINOS:
                malas_a = [o for o in range(self.opciones[a]) if self.tipo[a][o] == "media"]
                malas_b = [o for o in range(self.opciones[b]) if self.tipo[b][o] == "media"]
                if malas_a and malas_b and rng.random() < sinergia:
                    self.sinergias[(a, rng.choice(malas_a), b, rng.choice(malas_b))] = 0.12

        self.p_base = 1.0 if modo == "peor_caso" else p_base
        self._filas = {}
        self.cache = set()
        self.consultas = 0  # parejas (config, instancia) calculadas de verdad

    # ---- estructura interna por instancia ---------------------------
    def _fila(self, x):
        f = self._filas.get(x["id"])
        if f is not None:
            return f
        rng = np.random.default_rng(_semilla("inst", self.semilla, x["id"]))
        sup = [superficie_de(fam) for fam in x["ids"]]
        base_ok = bool(np.all(rng.random(len(sup)) < self.p_base))
        rompe = {}
        for r in RANURAS:
            for o in range(self.opciones[r]):
                u = rng.random(len(sup))
                rompe[(r, o)] = any(u[j] < self.pi[(r, o, s)] for j, s in enumerate(sup))
        inter = {k: bool(rng.random() < p) for k, p in self.interaccion.items()}
        rescate = {k: bool(rng.random() < p) for k, p in self.sinergias.items()}
        f = (base_ok, rompe, inter, rescate, x["ids"][0])
        self._filas[x["id"]] = f
        return f

    def _acierta(self, config, x, semilla):
        base_ok, rompe, inter, rescate, fam0 = self._fila(x)
        ignorar = ()
        ok = base_ok
        pares = [(a, config[a], b, config[b]) for a, b in PARES_VECINOS
                 if a in config and b in config]
        if self.sinergias:
            for k in pares:
                if k in self.sinergias:
                    ignorar = ignorar + ((k[0], k[1]), (k[2], k[3]))
                    if rescate[k]:
                        ok = True
        if ok:
            for r in RANURAS:
                if r in config and rompe[(r, config[r])] and (r, config[r]) not in ignorar:
                    ok = False
                    break
        if ok:
            for k in pares:
                if inter.get(k):
                    ok = False
                    break
        t = config.get("temperatura", 0.0)
        if t > 0:  # muestreo: ruido que depende de la semilla
            u = random.Random(_semilla("temp", semilla, x["id"], sorted(config.items()))).random()
            if u < 0.3 * t:
                ok = not ok
        return ok, fam0

    # ---- interfaz del oráculo del curso ------------------------------
    def ya_calculado(self, config, x, semilla=1):
        return (tuple(sorted(config.items())), x["id"], semilla) in self.cache

    def evaluar(self, config, instancias=None, semilla=1, **_):
        if instancias is None:
            instancias = self.datos
        kc = tuple(sorted(config.items()))
        aciertos, trazas = 0, []
        for x in instancias:
            k = (kc, x["id"], semilla)
            if k not in self.cache:
                self.cache.add(k)
                self.consultas += 1
            ok, fam = self._acierta(config, x, semilla)
            if ok:
                aciertos += 1
            else:
                trazas.append({"id": x["id"], "violo": fam, "salida": ""})
        n = len(instancias)
        return Resultado(aciertos / n if n else 0.0, trazas, n)

    def validar(self, config, n=None, semilla=1):
        conj = self.validacion if n is None else self.validacion[:n]
        return self.evaluar(config, conj, semilla)

    # ---- solo para los experimentos (el algoritmo NO lo usa) ---------
    def precision_verdadera(self, config, instancias):
        """Precisión sin contar consultas (para medir la calidad de lo elegido)."""
        return sum(self._acierta(config, x, 1)[0] for x in instancias) / len(instancias)

    def config_limpia(self, temperatura=0.0):
        return dict(self.limpia, temperatura=temperatura)

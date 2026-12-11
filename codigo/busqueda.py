# busqueda.py  -  Grupo G04
# Backtracking con poda + descenso por coordenadas sobre el oraculo del curso.
#
# Unidad de costo: una CONSULTA = una pareja (configuracion, instancia) que el
# modelo tiene que generar. Todo pasa por la funcion medir().

RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]

consultas = 0     # cuantas parejas (config, instancia) hemos pedido
historial = []    # precision de cada evaluacion, para dibujar la curva


def medir(oraculo, config, instancias):
    """Evalua una config y devuelve el CONJUNTO de ids que acierta."""
    global consultas
    r = oraculo.evaluar(config, instancias, semilla=1)
    consultas += len(instancias)
    historial.append(r.precision)
    fallos = {t["id"] for t in r.trazas}
    return {x["id"] for x in instancias} - fallos


# ----------------------------------------------------------------------------
# 1. BACKTRACKING CON PODA
#    Peor caso: T = n*d*k (paso A) + |C|*n (hojas) = Theta(|C|*n)
# ----------------------------------------------------------------------------

def backtracking(oraculo, k, instancias, max_hojas=None):
    n = len(instancias)

    # Paso A: medir cada instruccion SOLA -> d*k evaluaciones de n consultas
    A = {}
    for r in RANURAS:
        A[r] = [medir(oraculo, {r: o, "temperatura": 0.0}, instancias)
                for o in range(k)]

    # Lo mejor que puede aportar cada ranura libre: la union de sus opciones
    union = {r: set().union(*A[r]) for r in RANURAS}

    # Probar primero las opciones que mas aciertan solas
    orden = {r: sorted(range(k), key=lambda o: -len(A[r][o])) for r in RANURAS}

    mejor = {"aciertos": -1, "config": None, "hojas": 0, "podas": 0}

    def explorar(nivel, config, posibles):
        # Cota optimista: lo que sobrevive a las ranuras fijas Y a las libres
        cota = posibles
        for r in RANURAS[nivel:]:
            cota = cota & union[r]
        if len(cota) <= mejor["aciertos"]:
            mejor["podas"] += 1          # ninguna hoja de aca abajo puede ganar
            return
        if max_hojas and mejor["hojas"] >= max_hojas:
            return

        if nivel == len(RANURAS):        # HOJA: configuracion completa
            completa = dict(config, temperatura=0.0)
            aciertos = len(medir(oraculo, completa, instancias))   # n consultas
            mejor["hojas"] += 1
            if aciertos > mejor["aciertos"]:
                mejor["aciertos"], mejor["config"] = aciertos, completa
            return

        r = RANURAS[nivel]
        for o in orden[r]:
            config[r] = o
            explorar(nivel + 1, config, posibles & A[r][o])
            del config[r]

    explorar(0, {}, {x["id"] for x in instancias})
    return mejor["aciertos"] / n, mejor["config"], mejor


# ----------------------------------------------------------------------------
# 2. DESCENSO POR COORDENADAS
#    T = n0 + I * sum(k_r - 1) * n0 = O(I * k * n0)
# ----------------------------------------------------------------------------

def coordenadas(oraculo, k, instancias, inicio, max_pasadas=3):
    actual = dict(inicio)
    prec_actual = len(medir(oraculo, actual, instancias)) / len(instancias)

    for pasada in range(1, max_pasadas + 1):
        cambio = False
        for r in RANURAS:                    # una ranura a la vez
            for o in range(k):               # sus k opciones, las demas fijas
                if o == actual[r]:
                    continue
                candidata = dict(actual)
                candidata[r] = o
                prec = len(medir(oraculo, candidata, instancias)) / len(instancias)
                if prec > prec_actual:       # en empate se queda la actual
                    actual, prec_actual = candidata, prec
                    cambio = True
        print(f"pasada {pasada}: {prec_actual:.1%}  {actual}")
        if not cambio:                       # optimo local: nadie mejora
            break
    return prec_actual, actual

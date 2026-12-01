import numpy as np


# ============================================================
# 1. CONSTANTE DE DESINTEGRACION
# ============================================================

def lam(T12):

    if T12 <= 0:
        raise ValueError("El periodo de semidesintegracion debe ser positivo")

    return np.log(2) / T12


# ============================================================
# 2. MODELO ANALITICO DEL DECAIMIENTO
# ============================================================

def analitico(N0, l, t):

    return N0 * np.exp(-l * t)


# ============================================================
# 3. PROBABILIDAD DE DESINTEGRACION
# ============================================================

def probabilidad_desintegracion(l, dt):

    if l < 0 or dt <= 0:
        raise ValueError("Parametros no validos")

    return -np.expm1(-l * dt)


# ============================================================
# 4. SIMULACION POR INTERVALOS DE TIEMPO
# ============================================================

def simular_pasos(N0, l, dt, n_pasos, rng, exacto=True):

    if N0 < 0 or int(N0) != N0:
        raise ValueError("N0 debe ser un entero no negativo")

    if l < 0:
        raise ValueError("La constante de desintegracion no puede ser negativa")

    if dt <= 0 or n_pasos < 0:
        raise ValueError("El intervalo debe ser positivo y los pasos no negativos")

    if exacto:
        p = 1 - np.exp(-l * dt)

    else:
        p = min(l * dt, 1.0)

    N = np.empty(n_pasos + 1, dtype=int)

    N[0] = N0

    for k in range(n_pasos):

        desintegrados = rng.binomial(N[k], p)

        N[k + 1] = N[k] - desintegrados

    return N


# ============================================================
# 5. SIMULACION DE TIEMPOS DE VIDA INDIVIDUALES
# ============================================================

def simular_tiempos(N0, l, t, rng):

    if N0 < 0 or int(N0) != N0:
        raise ValueError("N0 debe ser un entero no negativo")

    if l <= 0:
        raise ValueError("La constante de desintegracion debe ser positiva")

    if np.any(np.asarray(t) < 0):
        raise ValueError("El tiempo no puede ser negativo")

    tiempos_vida = np.sort(rng.exponential(1 / l, int(N0)))

    poblacion = N0 - np.searchsorted(
        tiempos_vida,
        t,
        side="right"
    )

    return poblacion


# ============================================================
# 6. CADENA RADIACTIVA: ECUACIONES DE BATEMAN
# ============================================================

def bateman(N1_0, l1, l2, b, t, N2_0=0):

    if l1 <= 0 or l2 <= 0:
        raise ValueError("Las constantes deben ser positivas")

    if N1_0 < 0 or N2_0 < 0:
        raise ValueError("Las poblaciones iniciales no pueden ser negativas")

    if not 0 <= b <= 1:
        raise ValueError("La ramificacion debe estar entre 0 y 1")

    if np.any(np.asarray(t) < 0):
        raise ValueError("El tiempo no puede ser negativo")

    N1 = N1_0 * np.exp(-l1 * t)

    if np.isclose(l1, l2, rtol=1e-12, atol=0):

        N2 = np.exp(-l1 * t) * (
            N2_0 + b * l1 * N1_0 * t
        )

    else:

        N2 = (
            N2_0 * np.exp(-l2 * t)
            +
            b * N1_0 * l1 / (l2 - l1)
            * (np.exp(-l1 * t) - np.exp(-l2 * t))
        )

    return N1, N2


# ============================================================
# 7. SIMULACION MONTE CARLO DE UNA CADENA RADIACTIVA
# ============================================================

def simular_cadena(N0, l1, l2, b, t, rng):

    if N0 < 0 or int(N0) != N0:
        raise ValueError("N0 debe ser un entero no negativo")

    if l1 <= 0 or l2 <= 0:
        raise ValueError("Las constantes deben ser positivas")

    if not 0 <= b <= 1:
        raise ValueError("La ramificacion debe estar entre 0 y 1")

    if np.any(np.asarray(t) < 0):
        raise ValueError("El tiempo no puede ser negativo")

    # Tiempo de vida de cada nucleo padre

    t1 = rng.exponential(1 / l1, int(N0))

    # Determinar cuales desintegraciones producen el nucleo hijo

    hijo = rng.random(int(N0)) < b

    # Tiempo de vida del nucleo hijo

    t2 = t1[hijo] + rng.exponential(
        1 / l2,
        hijo.sum()
    )

    # Ordenar los tiempos de desintegracion

    t1_ordenado = np.sort(t1)

    t1_hijo = np.sort(t1[hijo])

    t2_ordenado = np.sort(t2)

    # Calcular las poblaciones en cada instante

    N1 = N0 - np.searchsorted(
        t1_ordenado,
        t,
        side="right"
    )

    N2 = (
        np.searchsorted(t1_hijo, t, side="right")
        -
        np.searchsorted(t2_ordenado, t, side="right")
    )

    return N1, N2


# ============================================================
# 8. FUNCIONES DE COMPATIBILIDAD CON EL CODIGO ANTERIOR
# ============================================================

def constante_desintegracion(T12):

    return lam(T12)


def decaimiento_exponencial(N0, tiempo, l):

    return analitico(N0, l, tiempo)


def cadena_radiactiva(N10, N20, l1, l2, tiempo, ramificacion=1.0):

    return bateman(
        N10,
        l1,
        l2,
        ramificacion,
        tiempo,
        N2_0=N20
    )

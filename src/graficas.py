from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# RUTAS Y PARAMETROS
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_RESULTADOS = RUTA_PROYECTO / "resultados"
RUTA_FIGURAS = RUTA_PROYECTO / "figuras"
RUTA_PARAMETROS = RUTA_PROYECTO / "datos" / "parametros.json"

RUTA_FIGURAS.mkdir(exist_ok=True)

# Leer los parametros del proyecto
with open(RUTA_PARAMETROS, "r", encoding="utf-8") as archivo:
    parametros = json.load(archivo)

T12 = parametros["T12_s"]
N0_LISTA = parametros["N0_lista"]

# Constante de desintegracion
lamb = np.log(2) / T12


# ============================================================
# FUNCION PARA GUARDAR LAS FIGURAS
# ============================================================

def guardar_figura(figura, nombre):
    """Guarda cada figura en formato PNG y PDF."""

    ruta_png = RUTA_FIGURAS / f"{nombre}.png"
    ruta_pdf = RUTA_FIGURAS / f"{nombre}.pdf"

    figura.savefig(ruta_png, dpi=300, bbox_inches="tight")
    figura.savefig(ruta_pdf, bbox_inches="tight")

    print(f"Figura guardada: {ruta_png}")
    print(f"Figura guardada: {ruta_pdf}")


# ============================================================
# FIGURA 1: DECAIMIENTO RADIACTIVO
# ============================================================

def grafica_decaimiento():

    datos = pd.read_csv(RUTA_RESULTADOS / "curvas_decaimiento.csv")

    tiempo = datos["t_s"].to_numpy()

    # Curva teorica normalizada
    teoria = np.exp(-lamb * tiempo)

    figura, ejes = plt.subplots(1, 2, figsize=(14, 5))

    # --------------------------------------------------------
    # Panel izquierdo: realizaciones individuales
    # --------------------------------------------------------

    eje = ejes[0]

    for N0 in N0_LISTA:

        columna = f"N0_{N0}_ejemplo"

        poblacion = datos[columna].to_numpy()

        # Normalizar la poblacion
        poblacion_normalizada = poblacion / N0

        # Evitar representar ceros en escala logaritmica
        poblacion_normalizada[poblacion_normalizada <= 0] = np.nan

        eje.plot(
            tiempo,
            poblacion_normalizada,
            linewidth=1,
            alpha=0.75,
            label=f"Simulacion N0 = {N0}"
        )

    eje.plot(
        tiempo,
        teoria,
        "k--",
        linewidth=2,
        label="Solucion teorica"
    )

    eje.set_yscale("log")
    eje.set_xlabel("Tiempo (s)")
    eje.set_ylabel("Poblacion normalizada N(t)/N0")
    eje.set_title("Decaimiento radiactivo")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(fontsize=8)

    # --------------------------------------------------------
    # Panel derecho: media y desviacion estandar
    # --------------------------------------------------------

    eje = ejes[1]

    for N0 in [100, 1000]:

        media = datos[f"N0_{N0}_media"].to_numpy()
        desviacion = datos[f"N0_{N0}_sd"].to_numpy()

        media_normalizada = media / N0
        desviacion_normalizada = desviacion / N0

        eje.plot(
            tiempo,
            media_normalizada,
            linewidth=1.8,
            label=f"Media N0 = {N0}"
        )

        eje.fill_between(
            tiempo,
            np.maximum(media_normalizada - desviacion_normalizada, 0),
            media_normalizada + desviacion_normalizada,
            alpha=0.2
        )

    eje.plot(
        tiempo,
        teoria,
        "k--",
        linewidth=2,
        label="Solucion teorica"
    )

    eje.set_xlabel("Tiempo (s)")
    eje.set_ylabel("Poblacion normalizada N(t)/N0")
    eje.set_title("Media y desviacion estandar")
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)

    figura.suptitle("Figura 1. Decaimiento radiactivo", fontsize=14)
    figura.tight_layout()

    guardar_figura(figura, "fig01_decaimiento")
    plt.close(figura)


# ============================================================
# FIGURA 2: FLUCTUACIONES ESTADISTICAS
# ============================================================

def grafica_fluctuaciones():

    datos_fluctuaciones = pd.read_csv(
        RUTA_RESULTADOS / "fluctuaciones.csv"
    )

    datos_curvas = pd.read_csv(
        RUTA_RESULTADOS / "curvas_decaimiento.csv"
    )

    figura, ejes = plt.subplots(1, 2, figsize=(14, 5))

    # --------------------------------------------------------
    # Panel izquierdo: desviacion relativa
    # --------------------------------------------------------

    eje = ejes[0]

    for N0 in N0_LISTA:

        seleccion = datos_fluctuaciones[
            datos_fluctuaciones["N0"] == N0
        ]

        media = seleccion["media"].to_numpy()
        desviacion_relativa = seleccion["desv_rel"].to_numpy()

        eje.loglog(
            media,
            desviacion_relativa,
            "o-",
            label=f"N0 = {N0}"
        )

    # Prediccion teorica de la desviacion relativa
    media_teorica = np.logspace(0, 5, 200)
    desviacion_teorica = 1 / np.sqrt(media_teorica)

    eje.loglog(
        media_teorica,
        desviacion_teorica,
        "k--",
        linewidth=2,
        label=r"Teoria: $1/\sqrt{N}$"
    )

    eje.set_xlabel("Poblacion media")
    eje.set_ylabel("Desviacion relativa")
    eje.set_title("Fluctuaciones relativas")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(fontsize=8)

    # --------------------------------------------------------
    # Panel derecho: desviacion estandar frente al tiempo
    # --------------------------------------------------------

    eje = ejes[1]

    N0 = 1000

    tiempo = datos_curvas["t_s"].to_numpy()
    desviacion = datos_curvas[f"N0_{N0}_sd"].to_numpy()

    probabilidad_supervivencia = np.exp(-lamb * tiempo)

    # Desviacion estandar binomial
    sd_binomial = np.sqrt(
        N0 * probabilidad_supervivencia
        * (1 - probabilidad_supervivencia)
    )

    # Desviacion estandar de Poisson
    sd_poisson = np.sqrt(
        N0 * probabilidad_supervivencia
    )

    eje.plot(
        tiempo,
        desviacion,
        label="Simulacion Monte Carlo",
        linewidth=1.5
    )

    eje.plot(
        tiempo,
        sd_binomial,
        "k--",
        linewidth=2,
        label="Prediccion binomial"
    )

    # La aproximacion de Poisson se representa cuando p es pequeno
    mascara_poisson = probabilidad_supervivencia <= 0.05

    eje.plot(
        tiempo[mascara_poisson],
        sd_poisson[mascara_poisson],
        ":",
        linewidth=2,
        label="Aproximacion de Poisson (p <= 0.05)"
    )

    eje.set_xlabel("Tiempo (s)")
    eje.set_ylabel("Desviacion estandar")
    eje.set_title(f"Desviacion estandar para N0 = {N0}")
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)

    figura.suptitle("Figura 2. Fluctuaciones estadisticas", fontsize=14)
    figura.tight_layout()

    guardar_figura(figura, "fig02_fluctuaciones")
    plt.close(figura)

# ============================================================
# FIGURA 3: DISCRETIZACION TEMPORAL
# ============================================================

def grafica_discretizacion():

    datos = pd.read_csv(
        RUTA_RESULTADOS / "discretizacion.csv"
    )

    figura, eje = plt.subplots(figsize=(8, 5))

    # Separar los dos metodos
    exacto = datos[
        datos["metodo"] == "1-exp(-lambda*dt)"
    ].sort_values("l_dt")

    aproximado = datos[
        datos["metodo"] == "lambda*dt"
    ].sort_values("l_dt")

    # Errores relativos expresados en porcentaje
    error_exacto = 100 * np.abs(exacto["error_rel"])
    error_aproximado = 100 * np.abs(aproximado["error_rel"])
    error_teorico = 100 * np.abs(aproximado["error_teo"])

    eje.plot(
        exacto["l_dt"],
        error_exacto,
        "o-",
        label="Error relativo: Metodo exacto: (simulacion)"
    )

    eje.plot(
        aproximado["l_dt"],
        error_aproximado,
        "s-",
        label="Error relativo: metodo lineal (simulacion)"
    )

    eje.plot(
        aproximado["l_dt"],
        error_teorico,
        "k--",
        linewidth=2,
        label="Error relativo teorico: metodo lineal"
    )

    eje.set_xlabel(r"$\lambda \Delta t$")
    eje.set_ylabel("Error relativo (%)")
    eje.set_title("Error asociado a la discretizacion temporal")
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)

    figura.tight_layout()

    guardar_figura(figura, "fig03_discretizacion")
    plt.close(figura)


# ============================================================
# FIGURA 4: CADENAS RADIACTIVAS
# ============================================================

def grafica_cadenas():

    cadenas = [
        (
            "Mo-99/Tc-99m",
            "cadena_Mo-99_Tc-99m.csv"
        ),
        (
            "Sr-90/Y-90",
            "cadena_Sr-90_Y-90.csv"
        ),
        (
            "Te-131m/Te-131 (sin equilibrio)",
            "cadena_Te-131m_Te-131_(sin_equilibrio).csv"
        )
    ]

    figura, ejes = plt.subplots(1, 3, figsize=(17, 5))

    for eje, (nombre, archivo) in zip(ejes, cadenas):

        datos = pd.read_csv(RUTA_RESULTADOS / archivo)

        tiempo = datos["t_h"].to_numpy()

        A1_teo = datos["A1_teo"].to_numpy()
        A2_teo = datos["A2_teo"].to_numpy()
        A1_MC = datos["A1_MC"].to_numpy()
        A2_MC = datos["A2_MC"].to_numpy()

        # Crear un segundo eje solamente para la cadena Te-131m/Te-131
        if "Te-131m" in nombre:
            eje_hijo = eje.twinx()
        else:
            eje_hijo = eje

        # Actividad del nucleo padre
        eje.plot(
            tiempo,
            A1_teo,
            color ="tab:blue",
            label="Padre: teoria",
            linewidth=1.8
        )

        eje.plot(
            tiempo,
            A1_MC,
            color="tab:orange",
            linestyle="--",
            label="Padre: Monte Carlo",
            alpha=0.8
        )

        # Actividad del nucleo hijo
        eje_hijo.plot(
            tiempo,
            A2_teo,
            color="tab:green",
            label="Hijo: teoria",
            linewidth=1.8
        )

        eje_hijo.plot(
            tiempo,
            A2_MC,
            color="tab:red",
            linestyle=":",
            label="Hijo: Monte Carlo",
            alpha=0.9
        )

        eje.set_xlabel("Tiempo (h)")
        eje.set_title(nombre)
        eje.grid(True, alpha=0.3)

        if "Te-131m" in nombre:

            eje.set_ylabel("Actividad del padre (desintegraciones/h)")
            eje_hijo.set_ylabel("Actividad de la hija (desintegraciones/h)")

            # Combinar las leyendas de ambos ejes
            lineas_padre = eje.get_lines()
            lineas_hijo = eje_hijo.get_lines()

            lineas = lineas_padre + lineas_hijo

            etiquetas = [
                linea.get_label()
                for linea in lineas
            ]

            eje.legend(
                lineas,
                etiquetas,
                fontsize=7,
                loc="upper right"
            )

        else:

            eje.set_ylabel("Actividad (desintegraciones/h)")
            eje.legend(fontsize=7)

    figura.suptitle(
        "Figura 4. Cadenas radiactivas",
        fontsize=14
    )

    figura.tight_layout()

    guardar_figura(figura, "fig04_cadenas")

    plt.close(figura)


# ============================================================
# EJECUCION DE TODAS LAS GRAFICAS
# ============================================================

def ejecutar_graficas():

    print("\n====================================")
    print("GENERACION DE GRAFICAS")
    print("====================================\n")

    print("1. Generando grafica de decaimiento...")
    grafica_decaimiento()

    print("\n2. Generando grafica de fluctuaciones...")
    grafica_fluctuaciones()

    print("\n3. Generando grafica de discretizacion...")
    grafica_discretizacion()

    print("\n4. Generando grafica de cadenas radiactivas...")
    grafica_cadenas()

    print("\n====================================")
    print("GRAFICAS GENERADAS CORRECTAMENTE")
    print("====================================")


if __name__ == "__main__":
    ejecutar_graficas()

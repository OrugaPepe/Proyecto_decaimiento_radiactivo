import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import modelo as M


# ============================================================
# 1. RUTAS Y LECTURA DE PARAMETROS
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_DATOS = RUTA_PROYECTO / "datos"
RUTA_RESULTADOS = RUTA_PROYECTO / "resultados"

RUTA_PARAMETROS = RUTA_DATOS / "parametros.json"

RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)


with open(RUTA_PARAMETROS, "r", encoding="utf-8") as archivo:

    par = json.load(archivo)


# Inicializar el generador de numeros aleatorios

rng = np.random.default_rng(par["semilla"])


# Parametros generales

T12 = par["T12_s"]

l = M.lam(T12)

N0_lista = par["N0_lista"]

repeticiones = par["repeticiones"]

tiempo_max = par["tiempo_max_s"]

dt = par["dt_s"]

dt_discretizacion = par["dt_discretizacion_s"]


# ============================================================
# 2. FUNCIONES PARA GUARDAR RESULTADOS
# ============================================================

def guardar_csv(datos, nombre):

    ruta = RUTA_RESULTADOS / f"{nombre}.csv"

    datos.to_csv(ruta, index=False)

    print(f"Archivo generado: {ruta}")


def guardar_json(datos, nombre):

    ruta = RUTA_RESULTADOS / f"{nombre}.json"

    with open(ruta, "w", encoding="utf-8") as archivo:

        json.dump(datos, archivo, indent=4, ensure_ascii=False)

    print(f"Archivo generado: {ruta}")


# ============================================================
# 3. DECAIMIENTO RADIACTIVO Y FLUCTUACIONES
# ============================================================

def generar_curvas_y_fluctuaciones():

    tiempos = np.arange(
        0,
        tiempo_max + dt / 2,
        dt
    )

    curvas = {"t_s": tiempos}

    filas = []

    pt = np.exp(-l * tiempos)

    for N0 in N0_lista:

        print(f"Simulando N0 = {N0}...")

        # Simulaciones independientes de nucleos individuales

        resultados = np.array([
            M.simular_tiempos(N0, l, tiempos, rng)
            for _ in range(repeticiones)
        ])

        # Una realizacion, promedio y desviacion estandar

        curvas[f"N0_{N0}_ejemplo"] = resultados[0]

        curvas[f"N0_{N0}_media"] = resultados.mean(axis=0)

        curvas[f"N0_{N0}_sd"] = resultados.std(axis=0)

        # Desviacion estandar teorica binomial

        sd_teo = np.sqrt(N0 * pt * (1 - pt))

        # Instantes seleccionados para estudiar fluctuaciones

        for T in (100, 200, 400):

            k = np.argmin(np.abs(tiempos - T))

            media = resultados[:, k].mean()

            sd = resultados[:, k].std()

            desv_rel = sd / media if media > 0 else np.nan

            # Comparacion estadistica con la prediccion teorica

            mascara = tiempos > 0

            chi2_red = np.mean(
                (
                    (resultados[:, mascara] -
                     N0 * pt[mascara])
                    /
                    np.maximum(sd_teo[mascara], 1e-9)
                ) ** 2
            )

            filas.append({
                "N0": N0,
                "t_s": tiempos[k],
                "media": media,
                "teo": N0 * pt[k],
                "sd": sd,
                "sd_teo": sd_teo[k],
                "desv_rel": desv_rel,
                "chi2_red": float(chi2_red)
            })

        # Ajuste de lambda mediante minimos cuadrados

        seleccion = (
            (tiempos < 3 * T12) &
            (tiempos > 0)
        )

        lambdas = []

        for Rk in resultados[:100]:

            ajuste = -np.polyfit(
                tiempos[seleccion],
                np.log(np.maximum(Rk[seleccion], 0.5)),
                1
            )[0]

            lambdas.append(ajuste)

        resumen[f"lambda_ajuste_N0_{N0}"] = {
            "media": float(np.mean(lambdas)),
            "sd": float(np.std(lambdas))
        }

    # Guardar archivos

    guardar_csv(
        pd.DataFrame(curvas),
        "curvas_decaimiento"
    )

    guardar_csv(
        pd.DataFrame(filas),
        "fluctuaciones"
    )


# ============================================================
# 4. ERROR DE DISCRETIZACION
# ============================================================

def generar_discretizacion():

    filas = []

    N0 = 100000

    for intervalo in dt_discretizacion:

        print(f"Estudiando dt = {intervalo} s...")

        n_pasos = int(round(tiempo_max / intervalo))

        tiempos = np.arange(n_pasos + 1) * intervalo

        for exacto in (True, False):

            # Realizar 20 simulaciones independientes

            resultados = np.array([
                M.simular_pasos(
                    N0,
                    l,
                    intervalo,
                    n_pasos,
                    rng,
                    exacto
                )
                for _ in range(20)
            ])

            promedio = resultados.mean(axis=0)

            # Ajustar la constante efectiva

            seleccion = (
                (tiempos < 3 * T12) &
                (tiempos > 0) &
                (promedio > 0)
            )

            lambda_efectiva = -np.polyfit(
                tiempos[seleccion],
                np.log(promedio[seleccion]),
                1
            )[0]

            error_rel = lambda_efectiva / l - 1

            # Error teorico

            if exacto:

                error_teo = 0.0

                metodo = "1-exp(-lambda*dt)"

            else:

                x = l * intervalo

                error_teo = (
                    -np.log1p(-x) / x - 1
                )

                metodo = "lambda*dt"

            filas.append({
                "dt_s": intervalo,
                "l_dt": l * intervalo,
                "metodo": metodo,
                "lambda_efectiva": lambda_efectiva,
                "error_rel": error_rel,
                "error_teo": error_teo
            })

    df_discretizacion = pd.DataFrame(filas)
    guardar_csv(
        df_discretizacion,
        "discretizacion"
    )
    resumen["discretizacion"] = df_discretizacion.to_dict(
       orient="records"
    )


# ============================================================
# 5. CADENAS RADIACTIVAS
# ============================================================

def generar_cadenas():

    filas = []

    for nombre, c in par["cadenas"].items():

        # Ignorar entradas auxiliares del JSON

        if nombre.startswith("_"):
            continue

        print(f"Simulando cadena: {nombre}")

        # Constantes de desintegracion en horas inversas

        l1 = M.lam(c["T1_h"])

        l2 = M.lam(c["T2_h"])

        # Tiempo de simulacion

        tiempos = np.linspace(
            0,
            c["t_max_h"],
            601
        )

        # Simulacion Monte Carlo

        N1s, N2s = M.simular_cadena(
            c["N0"],
            l1,
            l2,
            c["ramificacion"],
            tiempos,
            rng
        )

        # Solucion analitica mediante Bateman

        N1, N2 = M.bateman(
            c["N0"],
            l1,
            l2,
            c["ramificacion"],
            tiempos
        )

        # Conversion de poblaciones a actividades

        A1 = l1 * N1

        A2 = l2 * N2

        A1_MC = l1 * N1s

        A2_MC = l2 * N2s

        # Nombre del archivo

        clave = nombre.replace("/", "_").replace(" ", "_")

        datos_cadena = pd.DataFrame({
            "t_h": tiempos,
            "A1_teo": A1,
            "A2_teo": A2,
            "A1_MC": A1_MC,
            "A2_MC": A2_MC
        })

        guardar_csv(
            datos_cadena,
            f"cadena_{clave}"
        )

        # Tiempo del maximo de actividad del hijo

        if not np.isclose(l2, l1):

            t_maximo = np.log(l2 / l1) / (l2 - l1)

        else:

            t_maximo = np.nan

        # Comparacion entre Monte Carlo y teoria

        mascara = A2 > 0.01 * A2.max()

        if np.any(mascara):

            desv_rms = np.sqrt(
                np.mean(
                    ((A2_MC[mascara] - A2[mascara]) /
                     A2[mascara]) ** 2
                )
            )

        else:

            desv_rms = np.nan

        if np.isfinite(t_maximo) and t_maximo <=tiempos[-1]:

            k = np.argmin(np.abs(tiempos - t_maximo))

            cociente_max = (
                A2_MC[k] / A2[k]
                if A2[k] > 0 else np.nan
            )

        else:

            cociente_max = np.nan

        # Cociente teorico de equilibrio secular

        if l2 > l1:

            cociente_equilibrio = (
                c["ramificacion"] * l2 / (l2 - l1)
            )

        else:

            cociente_equilibrio = np.nan

        # Cociente final entre actividades simuladas

        if A1_MC[-1] > 0:

            cociente_final = A2_MC[-1] / A1_MC[-1]

        else:

            cociente_final = np.nan

        filas.append({
            "cadena": nombre,
            "T1_h": c["T1_h"],
            "T2_h": c["T2_h"],
            "b": c["ramificacion"],
            "t_max_A2_teo_h": t_maximo,
            "desv_rel_rms_A2": float(desv_rms),
            "A2_MC_sobre_teo_en_tmax": float(cociente_max),
            "cociente_equilibrio_teo": cociente_equilibrio,
            "cociente_A2_A1_final_MC": float(cociente_final)
        })

    df_cadenas = pd.DataFrame(filas)

    guardar_csv(
        df_cadenas,
        "cadenas"
    )

    resumen["cadenas"] = df_cadenas.to_dict(
        orient="records"
    )


# ============================================================
# 6. EJECUCION GENERAL DEL PROYECTO
# ============================================================

resumen = {
    "lambda_s": float(l)
}


def ejecutar_proyecto():

    print("\n====================================")
    print("PROYECTO: DECAIMIENTO RADIACTIVO")
    print("====================================\n")

    print("Constante de desintegracion:", l)

    print("\n1. Generando curvas y fluctuaciones...")

    generar_curvas_y_fluctuaciones()

    print("\n2. Estudiando la discretizacion...")

    generar_discretizacion()

    print("\n3. Simulando cadenas radiactivas...")

    generar_cadenas()

    print("\n4. Guardando resumen...")

    guardar_json(
        resumen,
        "resumen"
    )

    print("\n====================================")
    print("SIMULACION COMPLETADA")
    print("====================================")


if __name__ == "__main__":

    ejecutar_proyecto()
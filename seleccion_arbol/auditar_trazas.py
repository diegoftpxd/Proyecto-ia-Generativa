# Auditoría manual de trazas "exitosas" (recompensa 1), como en SWE-Bench+ (Aleithan et al., 2024): estima qué
# parte de los aciertos de cada modelo son genuinos. No necesita GPU ni paquetes adicionales. Desde esta carpeta:
#   python auditar_trazas.py muestrear                         elige la muestra y escribe auditoria/
#   python auditar_trazas.py muestrear --por-nivel 3 --modelos "Ministral 3 3B GRPO base paso 200" ...
#   python auditar_trazas.py resumir                           cuenta las etiquetas ya anotadas
#
# muestrear escribe dos archivos:
#   auditoria/trazas.md       cada traza completa, con el árbol y la respuesta óptima, para leerla
#   auditoria/anotaciones.csv una fila por traza, con la columna "etiqueta" vacía para anotar a mano
# Si anotaciones.csv ya existe, muestrear no lo sobrescribe: así no se pierden etiquetas.
#
# Etiquetas (columna "etiqueta"):
#   genuino     el razonamiento calcula bien y llega a la selección por buenas razones
#   errores     llega al óptimo, pero con cuentas o pasos equivocados que se compensan
#   adivinado   la selección no sale del razonamiento: aparece sin justificar o contradice lo calculado
#   atajo       usa una regla que no optimiza (por ejemplo, todos los positivos) y coincide con el óptimo
# Sirven de pista, no de juicio, las columnas automáticas: "forzada" (agotó los tokens y se forzó la respuesta),
# "menciona_optimo" (el puntaje óptimo aparece escrito en la traza) y "optimo_es_atajo" (un atajo ya lograba el
# óptimo, como pasa en los niveles 1 y 2).
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluacion import leer_resultados

CARPETA = Path("auditoria")
ETIQUETAS = ["genuino", "errores", "adivinado", "atajo"]
COLUMNAS = ["traza", "modelo", "nivel", "episodio", "intento", "tokens", "forzada", "menciona_optimo",
            "optimo_es_atajo", "etiqueta", "nota"]
# Los caminos de entrenamiento del enunciado. Un modelo sin carpeta en BaseLines/ se salta con un aviso.
MODELOS = [
    "Ministral 3 3B Reasoning bf16",
    "Ministral 3 3B SFT solver masivo",
    "Ministral 3 3B GRPO",
    "Ministral 3 3B solo GRPO paso 200",
    "Ministral 3 3B solo GRPO curriculo paso 200",
    "Ministral 3 3B DPO",
]


def muestrear(modelos: list[str], por_nivel: int, semilla: int) -> None:
    ruta_csv = CARPETA / "anotaciones.csv"
    if ruta_csv.exists():
        raise SystemExit(f"{ruta_csv} ya existe: bórralo o muévelo si quieres una muestra nueva.")
    azar = random.Random(semilla)
    elegidas = []
    for modelo in modelos:
        ruta = Path("BaseLines") / modelo / "baseline_test.jsonl"
        if not ruta.exists():
            print(f"Sin resultados de {modelo}: se omite.")
            continue
        exitosas = defaultdict(list)
        for fila in leer_resultados(ruta):
            if fila["recompensa"] == 1.0 and fila.get("texto_completo"):
                exitosas[fila["nivel"]].append(fila)
        for nivel in sorted(exitosas):
            # Ordenadas antes de muestrear: la muestra depende solo de la semilla, no del orden del archivo.
            candidatas = sorted(exitosas[nivel], key=lambda f: (str(f["episodio"]), f["intento"]))
            elegidas += azar.sample(candidatas, min(por_nivel, len(candidatas)))
        print(f"{modelo}: {sum(len(v) for v in exitosas.values())} trazas exitosas")

    CARPETA.mkdir(exist_ok=True)
    filas, partes = [], ["# Auditoría de trazas exitosas\n\nAnota cada traza en `anotaciones.csv`, por su número.\n"]
    for numero, f in enumerate(elegidas, 1):
        texto = f["texto_completo"]
        optimo_es_atajo = max(f["puntaje_voraz"], f["puntaje_sin_vecinos"]) >= f["puntaje_optimo"]
        filas.append({
            "traza": numero, "modelo": f["modelo"], "nivel": f["nivel"], "episodio": f["episodio"],
            "intento": f["intento"], "tokens": f["tokens"], "forzada": int(bool(f.get("respuesta_forzada"))),
            "menciona_optimo": int(str(f["puntaje_optimo"]) in texto), "optimo_es_atajo": int(optimo_es_atajo),
            "etiqueta": "", "nota": "",
        })
        partes.append(
            f"\n---\n\n## Traza {numero}: {f['modelo']}, nivel {f['nivel']}, {f['episodio']} (intento {f['intento']})\n\n"
            f"Puntaje óptimo {f['puntaje_optimo']}; regla simple {f['puntaje_voraz']}; sin vecinos "
            f"{f['puntaje_sin_vecinos']}. Respuesta: `{f['respuesta'].strip()[-80:]}`. "
            f"{f['tokens']} tokens{', respuesta forzada' if f.get('respuesta_forzada') else ''}.\n\n"
            f"<details><summary>Prompt</summary>\n\n```\n{f['prompt']}\n```\n</details>\n\n"
            f"```\n{texto}\n```\n"
        )
    with open(ruta_csv, "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)
    (CARPETA / "trazas.md").write_text("".join(partes), encoding="utf-8")
    print(f"{len(filas)} trazas en {CARPETA / 'trazas.md'}; anota en {ruta_csv}")


def resumir() -> None:
    with open(CARPETA / "anotaciones.csv", encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    desconocidas = {f["etiqueta"] for f in filas} - set(ETIQUETAS) - {""}
    if desconocidas:
        raise SystemExit(f"Etiquetas desconocidas: {sorted(desconocidas)}. Usa {ETIQUETAS}.")
    pendientes = sum(not f["etiqueta"] for f in filas)
    if pendientes:
        print(f"Faltan {pendientes} de {len(filas)} trazas por anotar: se cuentan solo las anotadas.")

    # Por modelo, y aparte para los niveles 3 a 8, donde ningún atajo llega al óptimo.
    grupos = defaultdict(list)
    for f in filas:
        if f["etiqueta"]:
            grupos[(f["modelo"], "todos")].append(f["etiqueta"])
            if int(f["nivel"]) >= 3:
                grupos[(f["modelo"], "3 a 8")].append(f["etiqueta"])
    filas_resumen = []
    for (modelo, niveles), etiquetas in sorted(grupos.items()):
        cuenta = Counter(etiquetas)
        filas_resumen.append({"modelo": modelo, "niveles": niveles, "anotadas": len(etiquetas),
                              **{e: cuenta[e] for e in ETIQUETAS},
                              "fraccion_genuina": round(cuenta["genuino"] / len(etiquetas), 3)})
    with open(CARPETA / "resumen.csv", "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=["modelo", "niveles", "anotadas", *ETIQUETAS, "fraccion_genuina"])
        escritor.writeheader()
        escritor.writerows(filas_resumen)
    for f in filas_resumen:
        print(f"{f['modelo']} (niveles {f['niveles']}): {f['fraccion_genuina']:.0%} genuinas de {f['anotadas']} "
              f"({', '.join(f'{e} {f[e]}' for e in ETIQUETAS)})")
    print(f"Resumen en {CARPETA / 'resumen.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría manual de trazas exitosas.")
    acciones = parser.add_subparsers(dest="accion", required=True)
    muestra = acciones.add_parser("muestrear", help="elige las trazas y escribe auditoria/")
    muestra.add_argument("--modelos", nargs="+", default=MODELOS, help="carpetas de BaseLines/")
    muestra.add_argument("--por-nivel", type=int, default=2, help="trazas exitosas por modelo y nivel")
    muestra.add_argument("--semilla", type=int, default=0)
    acciones.add_parser("resumir", help="cuenta las etiquetas de auditoria/anotaciones.csv")
    argumentos = parser.parse_args()
    if argumentos.accion == "muestrear":
        muestrear(argumentos.modelos, argumentos.por_nivel, argumentos.semilla)
    else:
        resumir()


if __name__ == "__main__":
    main()

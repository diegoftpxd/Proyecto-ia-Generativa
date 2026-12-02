# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.6",
#     "transformers>=5.0",
#     "peft>=0.17",
#     "accelerate>=1.10",
#     "mistral-common>=1.8",
# ]
# ///
# Genera pares de DPO con el propio Ministral 3 3B Reasoning (sin entrenar) y los guarda en datos/dpo_ministral.jsonl.
# Ejecutar desde esta carpeta:
#   uv run generar_dpo.py                                          todo con los valores por defecto
#   uv run generar_dpo.py --salida datos/dpo_prueba.jsonl --pares 10 --problemas 4
# Si se corta, volver a ejecutarlo con la misma --salida retoma: salta los problemas ya procesados.
#
# Cómo se arma cada par:
#   1. Para cada problema se generan --generaciones respuestas, igual que un grupo de GRPO (misma plantilla,
#      temperatura y presupuesto que la corrida 09), y reward() las califica.
#   2. Elegida: una respuesta óptima (recompensa 1) que terminó por sí misma.
#   3. Rechazada, en este orden de preferencia:
#        a) la respuesta válida peor con mayor recompensa entre --rechazo-minimo y --rechazo-maximo:
#           una solución plausible que se equivocó en algo, el error típico del modelo;
#        b) una respuesta cortada por el presupuesto (vale -1): enseña a terminar a tiempo, que es la falla más
#           común del modelo base (65 % de intentos forzados en el test). Se apaga con --sin-cortadas.
#   4. Hasta --pares-por-problema pares por problema, cada uno con una elegida distinta si hay varias.
# Un problema sin ninguna respuesta óptima, o sin ninguna peor, no da pares.
#
# Para que la muestra sea representativa, cada nivel tiene la misma cuota (--pares / niveles). Un nivel deja de
# generarse cuando llena su cuota o cuando procesa --max-problemas-por-nivel problemas (los niveles difíciles
# rara vez tienen una respuesta óptima, y así no consumen todo el cómputo).
#
# Archivos:
#   <salida>                    los pares, con el formato de datos/dpo.jsonl más los ids de tokens exactos
#                               (prompt_ids, chosen_ids, rejected_ids). entrenar_dpo.py usa los ids cuando están:
#                               Ministral razona dentro de [THINK], un token de control que se perdería al pasar
#                               la respuesta a texto y volver a tokenizarla.
#   <salida sin .jsonl>_grupos.jsonl    una fila por problema procesado: recompensas, tokens, cortadas y pares.
#                                       Sirve para retomar y para describir los datos en el paper.
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from entrenar_grpo import cargar_problemas, fines_de_secuencia, generar
from src.entorno import reward
from src.modelo_hf import extraer_respuesta, tokenizar_prompt

MODELO = "mistralai/Ministral-3-3B-Reasoning-2512"


def leer_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera pares de DPO con Ministral 3 3B Reasoning.")
    parser.add_argument("--modelo", default=MODELO, help="id en Hugging Face o carpeta local del modelo base")
    parser.add_argument("--datos", default="datos/entrenamiento.jsonl")
    parser.add_argument("--salida", default="datos/dpo_ministral.jsonl")
    # Los mismos niveles que la corrida 09 de solo GRPO, para comparar DPO y GRPO con los mismos datos de partida.
    parser.add_argument("--niveles", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--pares", type=int, default=300, help="pares en total; se reparten por igual entre niveles")
    parser.add_argument("--pares-por-problema", type=int, default=2)
    parser.add_argument("--max-problemas-por-nivel", type=int, default=120)
    parser.add_argument("--problemas", type=int, default=16, help="problemas que se generan juntos en cada ronda")
    parser.add_argument("--generaciones", type=int, default=8, help="respuestas por problema")
    parser.add_argument("--lote-generacion", type=int, default=64, help="respuestas que se generan a la vez")
    parser.add_argument("--tokens", type=int, default=3400, help="máximo de tokens por respuesta, como la corrida 09")
    parser.add_argument("--temperatura", type=float, default=1.0)
    parser.add_argument("--rechazo-minimo", type=float, default=0.0)
    parser.add_argument("--rechazo-maximo", type=float, default=0.9)
    parser.add_argument("--sin-cortadas", dest="cortadas", action="store_false",
                        help="no usa respuestas cortadas por el presupuesto como rechazadas")
    parser.add_argument("--semilla", type=int, default=0)
    return parser.parse_args()


def armar_pares(problema: dict, prompt_ids: list[int], respuestas: list[dict], argumentos, azar) -> list[dict]:
    # respuestas: una por generación, con ids, texto, recompensa y si terminó por sí misma.
    optimas = [r for r in respuestas if r["terminada"] and r["recompensa"] == 1.0]
    if not optimas:
        return []
    validas = sorted((r for r in respuestas if r["terminada"]
                      and argumentos.rechazo_minimo <= r["recompensa"] <= argumentos.rechazo_maximo),
                     key=lambda r: -r["recompensa"])
    cortadas = [r for r in respuestas if not r["terminada"]] if argumentos.cortadas else []
    # Primero la mejor válida peor, después una cortada, después el resto de las válidas peores.
    rechazadas = validas[:1] + cortadas[:1] + validas[1:]
    vistos, unicas = set(), []
    for r in rechazadas:
        if r["texto"] not in vistos:
            vistos.add(r["texto"])
            unicas.append(r)
    azar.shuffle(optimas)
    pares = []
    for numero, rechazada in enumerate(unicas[:argumentos.pares_por_problema]):
        elegida = optimas[numero % len(optimas)]
        pares.append({
            "id": f"dpo-ministral-{problema['id']}-{numero + 1}",
            "problema": problema["id"],
            "nivel": problema["nivel"],
            "prompt": problema["prompt"],
            "chosen": elegida["texto"],
            "rejected": rechazada["texto"],
            "recompensa_chosen": elegida["recompensa"],
            "recompensa_rejected": rechazada["recompensa"],
            "rejected_cortada": not rechazada["terminada"],
            "prompt_ids": prompt_ids,
            "chosen_ids": elegida["ids"],
            "rejected_ids": rechazada["ids"],
        })
    return pares


def leer_jsonl(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with open(ruta, encoding="utf-8") as archivo:
        return [json.loads(linea) for linea in archivo if linea.strip()]


def escribir_jsonl(ruta: Path, filas: list[dict], modo: str = "a") -> None:
    with open(ruta, modo, encoding="utf-8") as archivo:
        for fila in filas:
            archivo.write(json.dumps(fila, ensure_ascii=False) + "\n")


def main() -> None:
    argumentos = leer_argumentos()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No hay GPU disponible: la generación necesita CUDA.")
    dispositivo = torch.device("cuda", 0)
    torch.manual_seed(argumentos.semilla)

    salida = Path(argumentos.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_grupos = salida.with_name(salida.stem + "_grupos.jsonl")
    with open(salida.with_name(salida.stem + "_configuracion.json"), "w", encoding="utf-8") as archivo:
        json.dump(vars(argumentos), archivo, ensure_ascii=False, indent=2)

    # Al retomar, solo valen los pares de problemas que quedaron registrados en el archivo de grupos.
    grupos = leer_jsonl(ruta_grupos)
    procesados = {g["id"] for g in grupos}
    pares = [p for p in leer_jsonl(salida) if p["problema"] in procesados]
    escribir_jsonl(salida, pares, modo="w")
    pares_por_nivel = Counter(p["nivel"] for p in pares)
    problemas_por_nivel = Counter(g["nivel"] for g in grupos)

    tokenizador = AutoTokenizer.from_pretrained(argumentos.modelo)
    modelo = AutoModelForImageTextToText.from_pretrained(argumentos.modelo, dtype=torch.bfloat16).to(dispositivo)
    fin = fines_de_secuencia(tokenizador, modelo)
    relleno = tokenizador.pad_token_id if tokenizador.pad_token_id is not None else tokenizador.eos_token_id

    cuota = -(-argumentos.pares // len(argumentos.niveles))
    todos = cargar_problemas(argumentos.datos, argumentos.niveles)
    azar = random.Random(argumentos.semilla)
    for nivel in argumentos.niveles:
        # Orden fijo por semilla y nivel: al retomar se recorren los mismos problemas.
        pendientes = [p for p in todos if p["nivel"] == nivel]
        random.Random(f"dpo-{argumentos.semilla}-{nivel}").shuffle(pendientes)
        pendientes = [p for p in pendientes[:argumentos.max_problemas_por_nivel] if p["id"] not in procesados]

        while pendientes and pares_por_nivel[nivel] < cuota:
            ronda, pendientes = pendientes[:argumentos.problemas], pendientes[argumentos.problemas:]
            prompts = [list(tokenizar_prompt(tokenizador, p["prompt"], razonar=True)["input_ids"]) for p in ronda]
            generadas = generar(modelo, prompts, argumentos, relleno, fin, dispositivo)

            nuevos_pares, nuevos_grupos = [], []
            for numero, problema in enumerate(ronda):
                texto_prompt = tokenizador.decode(prompts[numero], skip_special_tokens=False)
                respuestas = []
                for ids, terminada in generadas[numero * argumentos.generaciones:(numero + 1) * argumentos.generaciones]:
                    texto = tokenizador.decode(ids, skip_special_tokens=True)
                    # Se califica igual que en GRPO y en la evaluación: lo que queda después del razonamiento.
                    respuestas.append({"ids": ids, "texto": texto, "terminada": terminada,
                                       "recompensa": reward(problema["prompt"], extraer_respuesta(texto_prompt, texto))})
                propios = armar_pares(problema, prompts[numero], respuestas, argumentos, azar)
                faltan = cuota - pares_por_nivel[nivel]
                propios = propios[:max(0, faltan)]
                pares_por_nivel[nivel] += len(propios)
                nuevos_pares += propios
                nuevos_grupos.append({
                    "id": problema["id"], "nivel": nivel, "recompensas": [r["recompensa"] for r in respuestas],
                    "tokens": [len(r["ids"]) for r in respuestas], "cortadas": [not r["terminada"] for r in respuestas],
                    "pares": len(propios),
                })
            # Primero los pares y después los grupos: si se corta entre los dos, al retomar se descartan esos pares.
            escribir_jsonl(salida, nuevos_pares)
            escribir_jsonl(ruta_grupos, nuevos_grupos)
            problemas_por_nivel[nivel] += len(ronda)
            optimas = sum(r == 1.0 for g in nuevos_grupos for r in g["recompensas"]) / (len(ronda) * argumentos.generaciones)
            print(f"Nivel {nivel}: {pares_por_nivel[nivel]}/{cuota} pares tras {problemas_por_nivel[nivel]} problemas "
                  f"(óptimas en la ronda {optimas:.2f})", flush=True)
        print(f"Nivel {nivel} listo: {pares_por_nivel[nivel]} pares de {problemas_por_nivel[nivel]} problemas", flush=True)

    total = sum(pares_por_nivel.values())
    print(f"Listo: {total} pares en {salida} ({dict(sorted(pares_por_nivel.items()))})")


if __name__ == "__main__":
    main()

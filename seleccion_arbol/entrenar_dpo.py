# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.6",
#     "transformers>=5.0",
#     "peft>=0.17",
#     "accelerate>=1.10",
#     "mistral-common>=1.8",
#     "matplotlib>=3.8",
# ]
# ///
# DPO con LoRA sobre Ministral 3 3B Reasoning, con los pares de generar_dpo.py (datos/dpo_ministral.jsonl) o
# los del profesor Qwen (datos/dpo.jsonl). En una GPU.
# Ejecutar desde esta carpeta:
#   uv run entrenar_dpo.py                                              todo con los valores por defecto
#   uv run entrenar_dpo.py --salida resultados/dpo_prueba --max-pasos 2
#   uv run entrenar_dpo.py --sft resultados/07_sft_ministral_solver_masivo/final --salida ...   DPO sobre un SFT
#
# Pérdida (Rafailov et al., 2023), con log p sumado sobre los tokens de cada respuesta:
#   margen = β × [(log π(elegida) - log π_ref(elegida)) - (log π(rechazada) - log π_ref(rechazada))]
#   pérdida = -log σ(margen)
# π es el modelo con el LoRA de DPO y π_ref el mismo modelo con el LoRA apagado, igual que el KL de
# entrenar_grpo.py: no hace falta una segunda copia del modelo en la GPU.
#
# Registros en la carpeta de salida:
#   perdida.csv   una fila por paso y conjunto: pérdida, margen medio y precisión (pares con margen > 0)
#   perdida.png   la pérdida y la precisión de entrenamiento y validación
#
# No usa TRL, por la misma razón que entrenar_grpo.py: el tokenizador de Mistral no tiene métodos que TRL usa.
# No retoma checkpoints: con 115 pares, el entrenamiento completo dura minutos.
import argparse
import csv
import json
import random
from pathlib import Path

from entrenar_grpo import log_probabilidades, rellenar, tasa_del_paso
from entrenar_sft import MODULOS_LORA
from src.modelo_hf import tokenizar_prompt

MODELO = "mistralai/Ministral-3-3B-Reasoning-2512"
COLUMNAS = ["paso", "conjunto", "perdida", "margen", "precision", "pares"]


def leer_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO con LoRA de Ministral 3 3B Reasoning.")
    parser.add_argument("--modelo", default=MODELO, help="id en Hugging Face o carpeta local del modelo base")
    # El camino 5 del enunciado es DPO solo: por defecto parte del modelo base.
    parser.add_argument("--sft", default=None, help="adaptador de entrenar_sft.py que se fusiona antes de DPO")
    # Por defecto, los pares del propio Ministral (generar_dpo.py). Los del profesor Qwen: --datos datos/dpo.jsonl
    parser.add_argument("--datos", default="datos/dpo_ministral.jsonl")
    parser.add_argument("--salida", default="resultados/11_dpo_ministral")
    parser.add_argument("--epocas", type=int, default=3)
    parser.add_argument("--max-pasos", type=int, default=-1, help="corta antes de las épocas; -1 no corta")
    parser.add_argument("--beta", type=float, default=0.1, help="cuánto puede alejarse el modelo de la referencia")
    parser.add_argument("--tasa", type=float, default=1e-5, help="learning rate")
    parser.add_argument("--calentamiento", type=int, default=3, help="pasos de subida lineal del learning rate")
    parser.add_argument("--lote", type=int, default=8, help="pares por paso de optimización")
    # Cada par son dos secuencias de hasta ~6000 tokens. Con 2 pares (4 secuencias), los logits en fp32
    # ocupan unos 10 GB.
    parser.add_argument("--micro-lote", type=int, default=2, help="pares por pasada hacia atrás")
    parser.add_argument("--largo-maximo", type=int, default=6144, help="tokens; los pares más largos se descartan")
    parser.add_argument("--fraccion-validacion", type=float, default=0.1)
    parser.add_argument("--rango-lora", type=int, default=64, help="alpha es el doble del rango")
    parser.add_argument("--semilla", type=int, default=0)
    return parser.parse_args()


def preparar_pares(tokenizador, ruta: str, largo_maximo: int, fraccion_validacion: float, semilla: int):
    with open(ruta, encoding="utf-8") as archivo:
        filas = [json.loads(linea) for linea in archivo if linea.strip()]
    pares = []
    for fila in filas:
        if "chosen_ids" in fila:
            # Pares de generar_dpo.py: los tokens exactos que generó el modelo, con [THINK] y con el fin de
            # secuencia solo si la respuesta terminó (una rechazada cortada no lo tiene).
            prompt, elegida, rechazada = fila["prompt_ids"], fila["chosen_ids"], fila["rejected_ids"]
        else:
            # Pares de texto (datos/dpo.jsonl, del profesor Qwen): igual que entrenar_sft.py, la plantilla de chat
            # con sus opciones por defecto y la respuesta con el fin de secuencia.
            prompt = list(tokenizar_prompt(tokenizador, fila["prompt"], razonar=None)["input_ids"])
            elegida, rechazada = (
                tokenizador(fila[clave], add_special_tokens=False)["input_ids"] + [tokenizador.eos_token_id]
                for clave in ("chosen", "rejected")
            )
        if len(prompt) + max(len(elegida), len(rechazada)) > largo_maximo:
            continue  # Truncar cortaría el bloque <respuesta>, que es justo lo que distingue a las dos
        pares.append({"problema": fila["problema"], "prompt": prompt, "elegida": elegida, "rechazada": rechazada})
    print(f"{len(pares)} de {len(filas)} pares caben en {largo_maximo} tokens")

    # Un problema puede tener varios pares: se separa por problema para que la validación no vea sus prompts.
    problemas = sorted({p["problema"] for p in pares})
    random.Random(semilla).shuffle(problemas)
    cantidad = max(1, round(len(problemas) * fraccion_validacion)) if fraccion_validacion > 0 else 0
    validacion = set(problemas[:cantidad])
    return [p for p in pares if p["problema"] not in validacion], [p for p in pares if p["problema"] in validacion]


def evaluar_pares(modelo, pares: list[dict], beta: float, relleno: int, dispositivo):
    # Devuelve la pérdida, el margen y si el modelo prefiere la elegida, por par. Con gradiente si el modelo entrena.
    import torch
    import torch.nn.functional as F

    secuencias = [p["prompt"] + p["elegida"] for p in pares] + [p["prompt"] + p["rechazada"] for p in pares]
    largos_prompt = [len(p["prompt"]) for p in pares] * 2
    ids, atencion, mascara = rellenar(secuencias, largos_prompt, relleno, dispositivo)
    actual = (log_probabilidades(modelo, ids, atencion, 1.0) * mascara).sum(-1)
    with torch.no_grad(), modelo.disable_adapter():
        referencia = (log_probabilidades(modelo, ids, atencion, 1.0) * mascara).sum(-1)
    ventaja = actual - referencia
    margen = beta * (ventaja[:len(pares)] - ventaja[len(pares):])
    return -F.logsigmoid(margen), margen.detach()


def registro(paso: int, conjunto: str, perdidas: list[float], margenes: list[float]) -> dict:
    return {
        "paso": paso,
        "conjunto": conjunto,
        "perdida": sum(perdidas) / len(perdidas),
        "margen": sum(margenes) / len(margenes),
        "precision": sum(m > 0 for m in margenes) / len(margenes),
        "pares": len(perdidas),
    }


def validar(modelo, pares: list[dict], argumentos, relleno: int, dispositivo, paso: int) -> dict | None:
    import torch

    if not pares:
        return None
    perdidas, margenes = [], []
    modelo.eval()
    with torch.no_grad():
        for inicio in range(0, len(pares), argumentos.micro_lote):
            perdida, margen = evaluar_pares(modelo, pares[inicio:inicio + argumentos.micro_lote], argumentos.beta,
                                            relleno, dispositivo)
            perdidas += perdida.tolist()
            margenes += margen.tolist()
    modelo.train()
    return registro(paso, "validacion", perdidas, margenes)


def guardar_grafico(filas: list[dict], carpeta: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figura, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for conjunto, estilo in (("entrenamiento", "-"), ("validacion", "o-")):
        puntos = [f for f in filas if f["conjunto"] == conjunto]
        if puntos:
            pasos = [f["paso"] for f in puntos]
            ejes[0].plot(pasos, [f["perdida"] for f in puntos], estilo, label=conjunto.capitalize())
            ejes[1].plot(pasos, [f["precision"] for f in puntos], estilo, label=conjunto.capitalize())
    ejes[0].axhline(0.6931, color="gray", linewidth=1, linestyle=":")  # -log σ(0): el punto de partida
    ejes[0].set_title("Pérdida DPO")
    ejes[1].set_title("Pares en que el modelo prefiere la elegida")
    for eje in ejes:
        eje.set_xlabel("Paso de optimización")
        eje.grid(alpha=0.3)
        eje.legend()
    figura.tight_layout()
    figura.savefig(carpeta / "perdida.png", dpi=120)
    plt.close(figura)


def main() -> None:
    argumentos = leer_argumentos()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No hay GPU disponible: el entrenamiento necesita CUDA.")
    if argumentos.sft and not (Path(argumentos.sft) / "adapter_config.json").exists():
        raise SystemExit(f"No hay un adaptador SFT en {argumentos.sft}: falta adapter_config.json.")

    dispositivo = torch.device("cuda", 0)
    torch.manual_seed(argumentos.semilla)
    salida = Path(argumentos.salida)
    salida.mkdir(parents=True, exist_ok=True)
    with open(salida / "configuracion.json", "w", encoding="utf-8") as archivo:
        json.dump(vars(argumentos), archivo, ensure_ascii=False, indent=2)

    tokenizador = AutoTokenizer.from_pretrained(argumentos.modelo)
    entrenamiento, validacion = preparar_pares(tokenizador, argumentos.datos, argumentos.largo_maximo,
                                               argumentos.fraccion_validacion, argumentos.semilla)
    relleno = tokenizador.pad_token_id if tokenizador.pad_token_id is not None else tokenizador.eos_token_id

    modelo = AutoModelForImageTextToText.from_pretrained(argumentos.modelo, dtype=torch.bfloat16)
    if argumentos.sft:
        modelo = PeftModel.from_pretrained(modelo, argumentos.sft).merge_and_unload()
    modelo.config.use_cache = False
    modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Sin dropout: la referencia (LoRA apagado) no lo tiene, y con él el margen inicial no sería 0.
    modelo = get_peft_model(modelo, LoraConfig(
        r=argumentos.rango_lora,
        lora_alpha=2 * argumentos.rango_lora,
        lora_dropout=0.0,
        target_modules=MODULOS_LORA,
        task_type="CAUSAL_LM",
    ))
    modelo.to(dispositivo)
    modelo.print_trainable_parameters()
    optimizador = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=argumentos.tasa,
                                    weight_decay=0.0)

    pasos_por_epoca = -(-len(entrenamiento) // argumentos.lote)
    total = pasos_por_epoca * argumentos.epocas
    if argumentos.max_pasos > 0:
        total = min(total, argumentos.max_pasos)
    print(f"{len(entrenamiento)} pares de entrenamiento, {len(validacion)} de validación, {total} pasos")

    filas = [f for f in [validar(modelo, validacion, argumentos, relleno, dispositivo, 0)] if f]
    azar = random.Random(argumentos.semilla)
    paso = 0
    while paso < total:
        orden = entrenamiento[:]
        azar.shuffle(orden)
        for inicio in range(0, len(orden), argumentos.lote):
            if paso >= total:
                break
            lote = orden[inicio:inicio + argumentos.lote]
            for grupo in optimizador.param_groups:
                grupo["lr"] = tasa_del_paso(paso, argumentos.tasa, argumentos.calentamiento)
            optimizador.zero_grad(set_to_none=True)
            perdidas, margenes = [], []
            for micro in range(0, len(lote), argumentos.micro_lote):
                perdida, margen = evaluar_pares(modelo, lote[micro:micro + argumentos.micro_lote], argumentos.beta,
                                                relleno, dispositivo)
                (perdida.sum() / len(lote)).backward()
                perdidas += perdida.tolist()
                margenes += margen.tolist()
            torch.nn.utils.clip_grad_norm_([p for p in modelo.parameters() if p.requires_grad], 1.0)
            optimizador.step()
            paso += 1

            filas.append(registro(paso, "entrenamiento", perdidas, margenes))
            print(f"Paso {paso}/{total}: pérdida {filas[-1]['perdida']:.4f}, precisión {filas[-1]['precision']:.2f}")
            if paso % pasos_por_epoca == 0 or paso == total:
                if (validada := validar(modelo, validacion, argumentos, relleno, dispositivo, paso)):
                    filas.append(validada)
                    print(f"  validación: pérdida {validada['perdida']:.4f}, precisión {validada['precision']:.2f}")
            with open(salida / "perdida.csv", "w", encoding="utf-8", newline="") as archivo:
                escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
                escritor.writeheader()
                escritor.writerows(filas)
            guardar_grafico(filas, salida)

    modelo.save_pretrained(str(salida / "final"))  # evaluar_sft.py lo acepta como --adaptador
    tokenizador.save_pretrained(str(salida / "final"))
    print(f"Listo: adaptador en {salida / 'final'}, pérdida en {salida / 'perdida.png'}")


if __name__ == "__main__":
    main()

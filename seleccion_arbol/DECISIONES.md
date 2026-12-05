# Decisiones y correcciones del ciclo de iteración

Este documento reúne los problemas que aparecieron al evaluar y entrenar, cómo se corrigieron y qué efecto tuvo cada cambio. Es la base de la sección "ciclo de iteración" del paper.

Todos los resultados finales usan la versión actual del verificador (`src/entorno.py` y `src/verificador.py`). Cuando el verificador cambió, se recalcularon las recompensas de los resultados anteriores.

## Resumen

| # | Problema | Decisión | Dónde |
| --- | --- | --- | --- |
| 1 | Una respuesta cortada por largo podía parecer válida | Recompensa -1 si la respuesta no termina | `src/verificador.py`, `src/modelo_hf.py`, `entrenar_grpo.py` |
| 2 | El modelo resolvía bien pero escribía mal la etiqueta | Verificador flexible con el formato | `src/verificador.py` |
| 3 | El verificador flexible se podía engañar | Solo vale la última lista, y casos tramposos inválidos | `src/verificador.py`, `PruebasReward` |
| 4 | Una regla simple sacaba buena nota sin optimizar | Árboles filtrados y recompensa relativa al mejor atajo | `src/generador.py`, `src/entorno.py` |
| 5 | Presupuesto de tokens distinto en evaluación y entrenamiento | 3400 + 200 en evaluación, 2048 o 3400 en GRPO | `evaluar_sft.py`, `entrenar_grpo.py` |
| 6 | Tokens de inicio duplicados y `[INST]` como texto | Tokenizar siempre dentro de la plantilla de chat | `src/modelo_hf.py` (`tokenizar_prompt`) |
| 7 | `stop_strings` y TRL fallan con el tokenizador de Mistral | Criterio de parada propio y GRPO/DPO sin TRL | `HastaCierre`, `entrenar_grpo.py`, `entrenar_dpo.py` |
| 8 | La respuesta forzada no cierra `[THINK]` | No se corrigió: se reporta como limitación | `src/modelo_hf.py` |
| 9 | Pocas trazas SFT del profesor en niveles altos | Trazas generadas por el solver | `src/trazas.py` |
| 10 | Truncar ejemplos SFT enseña a no cerrar la respuesta | Se descartan los ejemplos largos | `entrenar_sft.py`, `entrenar_dpo.py` |
| 11 | Grupos de GRPO sin señal | Niveles elegidos según el punto de partida, y luego currículo | `entrenar_grpo.py` |
| 12 | Detalles de GRPO que sesgan el gradiente | Dr. GRPO, un paso por lote, muestreo sin filtros | `entrenar_grpo.py` |
| 13 | Comparar corridas con distinto número de pasos o intentos | 200 pasos y 4 intentos por árbol para todos | `analisis_resultados.ipynb` |

## 1. Recompensa -1 cuando la respuesta se pasa del largo

**Problema.** Los modelos de razonamiento a menudo siguen pensando hasta agotar los tokens. Si se corta el texto a la mitad, pueden pasar dos cosas malas:

- La lista de nodos queda a medias, por ejemplo `<respuesta>1 3 5` cuando la respuesta completa era `1 3 5 8 12`. Un verificador ingenuo la leería como válida y le daría puntaje a una respuesta que el modelo nunca terminó.
- En el entrenamiento, si una respuesta cortada recibe 0 o una nota parcial, el modelo no aprende que debe terminar a tiempo.

En la primera prueba con Qwen 2B (1 de noviembre), 6 de las 7 respuestas inválidas se debieron a agotar los 12000 tokens. En la corrida 09 de solo GRPO, al inicio el 22 % de las respuestas se cortaba.

**Decisión.** Una respuesta que no termina vale **-1**, igual que una respuesta sin formato:

- **Verificador:** una lista que no se cierra con `<` (por ejemplo `<respuesta>1 3`) es inválida, porque podría estar cortada.
- **Evaluación** (`ModeloTransformers.generar`): si el modelo agota los 3400 tokens de razonamiento, se escribe `<respuesta>` y se le dan 200 tokens para completar la lista. Si esa lista tampoco se cierra, se deja sin cerrar y vale -1. El cierre solo se agrega si el modelo se detuvo por sí mismo antes del límite.
- **GRPO** (`entrenar_grpo.py`): no hay respuesta forzada. Una respuesta cortada por `--tokens` no tiene bloque de respuesta y vale -1.

**Efecto.** El modelo recibe una señal clara para responder dentro del presupuesto. En la corrida 09, las respuestas cortadas bajaron de 22 % en los primeros 50 pasos a 0 % desde el paso 50. Los modelos con SFT y GRPO dejaron de agotar el presupuesto en el test (0 % de intentos forzados en el GRPO paso 220).

**Costo.** -1 castiga igual una respuesta cortada casi correcta y una sin sentido. Se aceptó porque una respuesta sin terminar no se puede calificar con confianza.

## 2. Verificador flexible con el formato

**Problema.** En los primeros baselines, muchos modelos razonaban bien pero escribían la respuesta en otra forma: `</ respuesta>`, `<answer>1 3</answer>`, `1 and 3`, o solo la lista. Eso medía si copiaban la etiqueta, no si optimizaban.

**Decisión** (commit `0d4da81`, 6 de noviembre). El verificador usa la última lista de nodos escrita entre un `>` y el `<` siguiente, sin importar cómo se llame la etiqueta. Si no hay ninguna, acepta una respuesta que sea solo la lista. Acepta `y`, `and`, comas, punto y coma y `ninguno`.

**Efecto.** Se recalcularon las recompensas de todos los baselines con el verificador nuevo (6 y 9 de noviembre). Las respuestas inválidas pasaron a reflejar sobre todo cortes por largo, no problemas de formato.

## 3. Que el verificador flexible no se pueda engañar

**Problema.** Un verificador que acepta muchas formas abre la puerta a respuestas tramposas, que un modelo entrenado con RL podría aprender a explotar (*reward hacking*):

- Escribir varias listas y esperar que se tome la mejor.
- Escribir alternativas (`1 3 o 2`) o rangos (`1-3`).
- Repetir nodos o escribir una lista enorme con todos los números.

**Decisión.** Solo vale la **última** lista. Son inválidas las alternativas, los rangos, los decimales, el texto dentro de la lista, los nodos repetidos, los nodos fuera de rango y las listas de más de 2000 caracteres. `PruebasReward` en `src/test_ambiente.py` reúne estos casos.

**Efecto.** En las trazas de GRPO (`muestras.jsonl`) no se vio ninguna de estas trampas. La auditoría manual (`auditar_trazas.py`) sirve para buscar trampas que el verificador no cubra.

## 4. Que una regla simple no saque buena nota

**Problema.** "Elegir todos los nodos con valor positivo" es una regla que no optimiza nada. En muchos árboles al azar da un puntaje cercano al óptimo, así que un modelo podía sacar recompensa alta sin pensar.

**Decisión.**

- **Filtro en el generador:** se descarta un árbol si la regla simple logra más del 70 % del óptimo. Desde el nivel 3, se descarta también si el mejor de los dos atajos (regla simple o "sin vecinos") logra más del 90 %.
- **Recompensa relativa al mejor atajo:** igualar el atajo vale 0,5. Lo que está sobre 0,5 solo se gana superándolo.
- **Niveles 1 y 2 sin el segundo filtro, a propósito:** dejan aciertos fáciles para que haya señal de aprendizaje al comienzo.

**Efecto.** Ningún baseline supera en promedio al mejor atajo (todas las recompensas medias bajo 0,5). Eso confirma que el ambiente no se resuelve con una regla simple.

**Limitación.** En los niveles 1 y 2 un atajo suele lograr el óptimo, así que acertar ahí no prueba que el modelo optimice. La auditoría marca estos casos con la columna `optimo_es_atajo`.

## 5. Presupuesto de tokens

**Problema.** Si el presupuesto es muy grande, la evaluación y el entrenamiento son lentos. Si es muy chico, se castigan respuestas razonables.

**Decisión.**

| Uso | Presupuesto | Por qué |
| --- | --- | --- |
| Evaluación (todos los modelos) | 3400 para razonar + 200 para responder | El mismo del baseline de Ministral, para que todo sea comparable |
| GRPO sobre el SFT (08) | 2048 | El SFT usa una mediana de 1365 tokens en el nivel 8. Cortar en 2048 empuja a responder antes del límite de la evaluación sin castigar respuestas normales |
| Solo GRPO (09 y 10) | 3400 | El modelo base razona mucho más largo. Con 2048 casi todo se cortaría y no habría señal |

## 6. Tokenizar dentro de la plantilla de chat

**Problema** (commit `b599750`). Al tokenizar primero el texto de la plantilla y después el prompt, Llama recibía el token de inicio dos veces. En Mistral, los tokens de control como `[INST]` se codificaban como texto normal.

**Decisión.** `tokenizar_prompt` en `src/modelo_hf.py` tokeniza siempre con `apply_chat_template`. La usan la evaluación, el SFT, el GRPO y el DPO, así que el modelo ve el mismo comienzo al entrenar y al evaluar.

## 7. El tokenizador de Mistral y TRL

**Problema.** El tokenizador de Ministral (`MistralCommonBackend`) no tiene varios métodos internos que usan `stop_strings` de `generate` y la biblioteca TRL.

**Decisión** (commit `c23d946`). `HastaCierre` reemplaza a `stop_strings`: corta la generación cuando aparece `</respuesta>` y solo necesita `decode`. GRPO y DPO se implementaron a mano con ids de tokens, sin TRL.

**Efecto.** Hay más código propio, pero todo el control queda en el repositorio: la pérdida, el muestreo y la referencia se pueden leer y explicar en el paper.

## 8. La respuesta forzada no cierra `[THINK]` (no corregido)

**Problema.** Al forzar la respuesta, `ModeloTransformers` solo cierra un razonamiento abierto con `<think>`. Ministral razona dentro de `[THINK]`, así que ese bloque queda abierto y el modelo base suele seguir razonando en vez de escribir la lista.

**Efecto medido.** El 45 % de los intentos forzados del modelo base en bf16 son inválidos, contra 12 % en 4 bits. Esto infla sus respuestas inválidas (31,6 %) y baja su recompensa media.

**Decisión.** No se corrigió, para no cambiar la evaluación a mitad del proyecto. Los modelos se comparan por pass@1, que este problema afecta poco, y el efecto se reporta aparte (sección 6 del notebook). Los modelos entrenados casi nunca agotan el presupuesto, así que no les afecta.

## 9. Trazas para el SFT

**Problema.** Las trazas de Qwen 3.5 9B (`datos/sft.jsonl`) solo alcanzaron 473 de 500. En el nivel 4 el 95 % de las respuestas se cortaba, y no hubo trazas desde el nivel 5.

**Decisión.** Se generaron trazas con el solver de programación dinámica, que son correctas por construcción: primero 473 (las mismas que Qwen, para comparar el estilo) y después 6334 de todos los niveles (`sft_solver_masivo.jsonl`).

**Efecto.** El SFT con trazas del solver sube el pass@1 en el test de 0,325 a 0,664. El SFT con trazas de Qwen llega a 0,433.

## 10. Descartar, no truncar, los ejemplos largos

**Problema.** Si se corta un ejemplo de SFT para que quepa en el largo máximo, se pierde el final, que es justo el bloque `<respuesta>`. El modelo aprendería a no cerrar la respuesta.

**Decisión.** `entrenar_sft.py` y `entrenar_dpo.py` descartan los ejemplos que no caben en `--largo-maximo` (6144 tokens) e informan cuántos quedaron.

## 11. Grupos de GRPO sin señal y currículo

**Problema.** GRPO compara las 8 respuestas de un mismo problema. Si todas sacan la misma recompensa, la ventaja es 0 y el grupo no aporta nada: el tiempo de GPU de esas 8 respuestas se pierde.

- Con el SFT solver, los niveles 1 a 4 tienen pass@1 de 0,91 o más: casi todos sus grupos serían iguales.
- En la corrida 09 (solo GRPO, niveles 2 a 6), la fracción de grupos con señal del nivel 2 bajó de 85 % al comienzo a 11 % entre los pasos 200 y 250.

**Decisión.**

1. GRPO sobre el SFT (08) entrena solo con los niveles 5 a 8.
2. Solo GRPO (09) entrena con los niveles 2 a 6, donde el modelo base tiene aciertos ocasionales.
3. **Currículo** (corrida 10, `--curriculo`): en cada paso, cada nivel recibe un peso proporcional a $p(1-p)$, donde $p$ es su tasa reciente de respuestas óptimas (Foster y Foerster, 2025). Así se eligen más los niveles que el modelo resuelve "a veces". Un 20 % del lote se reparte en partes iguales para que ningún nivel deje de medirse.

**Efecto.** Se mide comparando la corrida 10 con el paso 200 de la 09 (sección 9 del notebook).

**Resultado del currículo v1 y corrección (v2).** La corrida 10 logró 345 óptimas de 640 en el test, contra 360 del paso 200 de la 09; la pérdida se concentró en los niveles 5 (42 contra 52) y 6 (7 contra 12). Las métricas de entrenamiento muestran por qué:

- El criterio $p(1-p)$ supone una recompensa binaria. Aquí la recompensa es graduada: en el nivel 6 casi no hay óptimas ($p \approx 0{,}05$), pero el 100 % de sus grupos tiene señal, porque las respuestas válidas difieren en calidad. El currículo le dio a ese nivel un peso de solo 0,06 a 0,12 y lo vio la mitad de veces que la mezcla uniforme.
- Al partir con $p = 0{,}5$, el primer bloque de 50 pasos gastó el 37 % de las respuestas en el nivel 2, que ya tenía 71 % de óptimas.
- La mezcla uniforme ya tenía entre 70 % y 90 % de grupos con señal, así que el margen de mejora era menor de lo supuesto.

El **currículo v2** (`--curriculo --curriculo-criterio senal --curriculo-calentamiento 10`, corrida 12) mide directamente lo que da gradiente: el peso de cada nivel es proporcional a $s$, la media móvil de su fracción de grupos con recompensas distintas. $s$ parte en 1 y los primeros 10 pasos son uniformes, para medir todos los niveles antes de ponderar. Se conservan la media móvil ($\alpha = 0{,}2$) y el 20 % de mezcla uniforme. Con las fracciones de señal del final de la corrida 09 (0,29; 0,54; 0,68; 0,90; 1,00 en los niveles 2 a 6), v2 daría pesos de 0,11; 0,17; 0,20; 0,25; 0,28: menos peso a los niveles resueltos sin abandonar los difíciles.

## 12. Detalles del gradiente en GRPO

Cada uno evita un sesgo conocido. Todos están comentados en `entrenar_grpo.py`.

| Decisión | Por qué |
| --- | --- |
| Ventaja = recompensa menos la media del grupo, sin dividir por la desviación (Dr. GRPO) | Dividir da más peso a los grupos casi iguales, donde la diferencia es casi ruido |
| Se divide la pérdida por una constante, no por el largo de cada respuesta | Dividir por el largo favorece las respuestas largas cuando la ventaja es negativa |
| Un solo paso de gradiente por lote generado | El lote viene del modelo actual, así que el recorte de PPO no actúa y no hace falta |
| Muestreo con `top_k=0` y `top_p=1` | Se muestrea de la misma distribución cuyas probabilidades se optimizan |
| LoRA sin dropout | Con dropout, las probabilidades optimizadas no serían las del modelo que generó |
| Si ningún grupo tiene señal, no se actualiza | Así el momento de AdamW no mueve los pesos sin razón |
| `beta = 0` (sin KL) | Ahorra una pasada por el modelo de referencia. El LoRA ya limita cuánto cambia el modelo |

## 13. Comparaciones justas

- **Mismo número de intentos:** algunos baselines tienen 6 intentos por árbol en ciertos niveles. El notebook usa solo los intentos 1 a 4 de cada modelo.
- **pass@k sin sesgo:** se usa el estimador de Chen et al. (2021), $1 - \binom{n-c}{k} / \binom{n}{k}$, con todos los intentos de cada árbol.
- **Mismos pasos de GRPO:** la corrida 09 llegó a unos 248 pasos, pero se compara su checkpoint del paso 200 con la corrida 10 de 200 pasos. Como la tasa de aprendizaje es constante después del calentamiento, ese checkpoint equivale a una corrida de 200 pasos.
- **Huecos en los registros:** en `09_grpo_ministral_base/metricas.csv` faltan los pasos 20 a 31. El checkpoint no se ve afectado, pero las curvas tienen un hueco ahí.
- **Intervalos de confianza:** bootstrap por árbol y diferencias pareadas, porque todos los modelos responden los mismos árboles del test.

## 14. Pares de DPO generados por el propio Ministral

**Problema.** Los pares originales (`datos/dpo.jsonl`) eran pocos y no servían bien para Ministral:

- Solo 115 pares, de los niveles 2 y 3. Un par solo existía si el profesor fallaba con una respuesta razonable y después acertaba, y en el nivel 4 casi todo se cortaba.
- El texto era de Qwen, sin el bloque `[THINK]` con que razona Ministral. DPO funciona mejor cuando los pares vienen del mismo modelo que se entrena.
- Generarlos costó unas 43 horas en un PC (unos 22 minutos por par).

**Decisión.** `generar_dpo.py` genera los pares con Ministral base en el clúster, con el mismo muestreo que un grupo de GRPO (8 respuestas por problema, temperatura 1,0, 3400 tokens, niveles 2 a 6):

- **Elegida:** una respuesta óptima que terminó por sí misma.
- **Rechazada:** primero la respuesta válida peor con mayor recompensa (una solución plausible con un error). Después, una respuesta cortada por largo, porque cortarse es la falla más común del modelo base.
- **Cuota pareja por nivel** (60 pares cada uno), con un tope de 120 problemas por nivel para que los niveles difíciles no consuman todo el cómputo.
- **Ids de tokens exactos:** se guardan los tokens que generó el modelo. Si se pasara a texto y se volviera a tokenizar, se perdería el token `[THINK]`.

**Costo estimado.** 2 a 3 horas de una H100 para unos 300 pares, contra unas 90 horas con el método anterior.

**Para comparar con justicia.** Los pares salen del modelo base, no del modelo que aprendió con GRPO, así que DPO no aprovecha lo que aprendió GRPO.

## Limitaciones que quedan

- 20 árboles por nivel en el test: los intervalos por nivel son anchos.
- Una sola semilla por corrida de entrenamiento.
- En los niveles 5 y 6 el modelo base casi nunca acierta, así que `generar_dpo.py` puede no llenar su cuota de pares en esos niveles. El archivo `_grupos.jsonl` muestra cuántos salieron.
- La respuesta forzada se califica igual que las demás, aunque el modelo no terminó de razonar.

# CaroM - Pre-entrega 6: Orquestador multi-agente especializado

[![Python Tests](https://github.com/carolinamolfino-bsas/CaroM-Orquestador-MultiAgente/actions/workflows/tests.yml/badge.svg)](https://github.com/carolinamolfino-bsas/CaroM-Orquestador-MultiAgente/actions/workflows/tests.yml)

Prototipo de un **orquestador multi-agente de análisis e investigación** con LangGraph. Un **Supervisor** recibe la pregunta y delega en dos especialistas:
- un **Investigador**, que consulta la base de conocimiento;
- un **Analista**, que procesa los datos que trajo el investigador.

Después decide si la tarea está completa, si algún especialista tiene que refinar su trabajo, o si corresponde cerrar con la síntesis. Antes del `END`, un nodo de **Validación** controla la respuesta con una rúbrica.

El caso de uso es **TecnoSur**, una tienda ficticia de accesorios de computación. Una pregunta típica cruza dos dominios y necesita una síntesis final:

> *"¿Qué opinan los clientes de la Webcam HD y cómo vienen sus ventas? ¿Conviene reponer stock?"*

Para responderla, los agentes se reparten el trabajo:
- el **investigador** trae las reseñas y las ventas;
- el **analista** calcula el sentimiento, la tendencia, las devoluciones y la cobertura de stock;
- la **síntesis** redacta la respuesta y la **validación** comprueba cada cifra contra la evidencia.

Funciona con dos modelos gratuitos:
- **Groq** (`openai/gpt-oss-120b`): un modelo remoto grande, con plan gratuito y API compatible con OpenAI. **Con él se hizo la corrida real de esta entrega: 17/17 chequeos** (ver [Resultados](#resultados-de-la-ejecución-real)).
- **Ollama local** (`qwen2.5:7b`): corre en la PC y no necesita API key.

También acepta OpenAI o Anthropic.

## El grafo

```mermaid
graph TD;
	__start__([__start__])
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintesis(sintesis)
	validacion(validacion)
	__end__([__end__])
	__start__ --> supervisor;
	analista --> supervisor;
	investigador --> supervisor;
	sintesis --> validacion;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintesis;
	validacion -.-> __end__;
	validacion -.-> supervisor;
```

Las flechas punteadas son **aristas condicionales**:
- El supervisor elige el destino con una función de retorno `Literal["investigador", "analista", "sintesis"]`.
- La validación devuelve `Literal["supervisor", "__end__"]`.

El diagrama se genera desde el código con `python graph.py`, que usa `graph.get_graph().draw_mermaid()`. El notebook de demo también intenta dibujar el PNG con `draw_mermaid_png()`.

### La cadena principal

Está en `graph.py`, en la función `build_graph`:

```python
grafo = StateGraph(EstadoOrquestador)
grafo.add_node("supervisor", crear_nodo_supervisor(modelos.supervisor, settings))
grafo.add_node("investigador", investigador)        # agente ReAct + herramientas de consulta
grafo.add_node("analista", analista)                # agente ReAct + herramientas de cálculo
grafo.add_node("sintesis", crear_nodo_sintesis(modelos.sintesis))
grafo.add_node("validacion", crear_nodo_validacion(settings))

grafo.add_edge(START, "supervisor")
grafo.add_conditional_edges("supervisor", ruta_supervisor)    # Literal → investigador | analista | sintesis
grafo.add_edge("investigador", "supervisor")
grafo.add_edge("analista", "supervisor")
grafo.add_edge("sintesis", "validacion")
grafo.add_conditional_edges("validacion", ruta_validacion)    # Literal → supervisor | END
return grafo.compile(name="orquestador")
```

## Cómo cumple la consigna

| Requisito | Dónde |
|---|---|
| Topología jerárquica con nodo `Supervisor` (router y control de flujo) | `supervisor.py`: salida estructurada `DecisionSupervisor` y `ruta_supervisor` con retorno `Literal` |
| Agente de Búsqueda/Investigación con herramientas | `agents/research_agent.py`: `buscar_productos`, `obtener_resenas`, `obtener_ventas` |
| Agente de Análisis/Cómputo | `agents/analyst_agent.py`: `analizar_sentimiento`, `analizar_ventas`, `calcular`, y validación de esquemas con Pydantic |
| Estado compartido estructurado: qué agente aportó qué | `state.py`: `EstadoOrquestador(MessagesState)` con `contribuciones`, `evidencia`, `next_agent` y `task_completed` |
| Flujo de supervisión: completar o refinar | Rúbrica de suficiencia en el prompt del supervisor, y nodo `validacion` que devuelve el trabajo al supervisor con observaciones |
| `StateGraph`, `add_node` y aristas condicionales | `graph.py`, función `build_graph` |
| Al menos una herramienta funcional | Funciones propias que consultan una base SQLite (opción permitida por la consigna) |
| Nodo de validación antes del `END` | `validacion.py`: rúbrica determinista |
| Diagrama del grafo y explicación de la topología y los conflictos | Este README |
| Video o notebook que demuestre la delegación | `demo_delegacion.ipynb`, ejecutado con el modelo real |

## Por qué esta topología

Elegí un **supervisor central (estrella jerárquica)** en lugar de una cadena fija o de agentes que se hablan entre sí:
- **El orden no es fijo.** Según la pregunta, el supervisor puede:
  - llamar sólo al investigador (un producto que no existe);
  - llamar a los dos (el caso típico);
  - repetir uno para refinar (falta un dato);
  - no llamar a ninguno (una pregunta fuera de tema).

  Una cadena `investigador → analista` haría trabajo inútil en esos casos.
- **Un solo punto de decisión.** Los especialistas no se llaman entre sí: siempre vuelven al supervisor. Así el control de flujo, los límites de pasos y la rúbrica están en un único lugar y el recorrido es fácil de seguir (ver la traza).
- **Responsabilidades separadas.** El investigador sólo *trae* datos y no calcula. El analista sólo *procesa* lo que hay y no consulta la base. Las herramientas de cada uno están acotadas a su rol.

La validación es un nodo aparte y **determinista**, no otro LLM. Una rúbrica en código no se deja convencer por una respuesta bien redactada, y además se puede testear.

## Estado compartido (`state.py`)

`EstadoOrquestador` es un `TypedDict` que hereda de `MessagesState` (paso sugerido 1). Sus campos:

| Campo | Para qué | Reducer |
|---|---|---|
| `messages` | Conversación visible: pregunta, resumen de cada especialista y respuesta final | `add_messages` |
| `next_agent` | Decisión del supervisor (`investigador`, `analista` o `sintesis`) | se reemplaza |
| `instruccion` | Tarea concreta para el especialista elegido | se reemplaza |
| `contribuciones` | **Quién aportó qué**: una `Contribucion` (agente, instrucción, herramientas, conclusión, claves de evidencia, ok) por intervención | `operator.add` (nadie pisa el aporte de otro) |
| `evidencia` | **Lo que devolvieron las herramientas**, por clave (`obtener_ventas:P01`, `analizar_ventas:P01`…) | `fusionar_evidencia` (suma claves; un refinamiento reemplaza su versión anterior) |
| `pasos`, `intentos_validacion` | Contadores para cortar bucles | `operator.add` |
| `task_completed`, `observaciones`, `respuesta_final` | Cierre y feedback de la validación | se reemplaza |

Los nodos **nunca mutan el estado**: devuelven un diccionario con lo que agregan, y LangGraph lo combina con los reducers. Así no se pierde contexto aunque los nodos sean asíncronos.

## Los especialistas (`agents/`)

Cada especialista es un **agente ReAct** con su propio prompt y herramientas acotadas. Se crea con `create_agent` de LangChain 1.x, que es el reemplazo oficial de `create_react_agent`: en LangGraph 1.x, `langgraph.prebuilt.create_react_agent` está marcado como *deprecated* y apunta a `langchain.agents.create_agent`.

| Agente | Herramientas | Qué hace |
|---|---|---|
| **Investigador** | `buscar_productos(nombre)`, `obtener_resenas(producto_id)`, `obtener_ventas(producto_id, meses)` | Resuelve el producto y trae reseñas, ventas, devoluciones y stock de la base SQLite (aiosqlite) |
| **Analista** | `analizar_sentimiento(producto_id)`, `analizar_ventas(producto_id)`, `calcular(expresion)` | Valida la evidencia contra **esquemas Pydantic**, calcula sentimiento, tendencia (pendiente por mínimos cuadrados), variación, tasa de devolución y cobertura de stock, y hace cuentas puntuales con un evaluador seguro, sin `eval()` |

**Los números los calcula Python, no el LLM.** El modelo decide *qué* calcular y lo interpreta.

El análisis de sentimiento es un léxico en español con negaciones e intensificadores ("no lo recomiendo", "muy buena"). Es transparente y reproducible, aunque no es un modelo entrenado.

## Supervisor y validación

**Supervisor** (`supervisor.py`). Responde "dada la conversación actual, ¿quién debe intervenir ahora o es momento de finalizar?" con una salida estructurada `DecisionSupervisor` (`siguiente`, `instruccion`, `motivo`). Esa salida se mapea a los nombres de los nodos del grafo.

Su prompt incluye una **rúbrica de suficiencia**. Sólo puede finalizar cuando se cumple todo esto:
- cada producto de la pregunta tiene evidencia del investigador;
- cada aspecto que la pregunta pide interpretar tiene análisis del analista;
- no queda ningún error sin resolver;
- ya se corrigieron las observaciones de la validación.

**Validación** (`validacion.py`). Antes del `END` aplica tres reglas:
1. La respuesta no está vacía.
2. Todo dato que trajo el investigador tiene su análisis.
3. **Cada cifra de la respuesta aparece en la evidencia de las herramientas** (o en la pregunta).

Si alguna regla falla, la tarea vuelve al supervisor con observaciones concretas y él decide quién refina. Después de `MAX_REINTENTOS_VALIDACION` rechazos, el sistema cierra igual pero **con un aviso visible**: nunca entrega como válida una respuesta que no pasó la rúbrica.

## Cómo se manejan los conflictos entre agentes

- **Fuente única de verdad.** Cuando lo que "dice" un agente no coincide con los datos, gana la `evidencia`. Ese campo sólo lo escriben las herramientas, y la validación rechaza cualquier cifra de la respuesta que no esté ahí. Por ejemplo, si la síntesis dice "creció 300 %" y la evidencia dice 128 %, la respuesta vuelve a corregirse. Hay un test para ese caso.
- **Dependencias.** Si el analista arranca sin datos, su herramienta no inventa nada: devuelve un error ("el investigador tiene que traer las reseñas de P01"). El supervisor ve ese aporte marcado *con errores* y manda al investigador. Hay un test que recorre ese camino.
- **Refinamientos.** Si un especialista vuelve a traer o recalcular un dato, la versión nueva reemplaza a la anterior en `evidencia`, pero el historial completo queda en `contribuciones`.
- **Ambigüedad.** Si la búsqueda devuelve varios productos ("auriculares"), el investigador no elige uno: informa todos, y la síntesis los nombra o pide aclaración.
- **Salida inválida del supervisor.** Si el modelo no devuelve un JSON válido para `DecisionSupervisor`, se decide con una **regla de respaldo** fija (primero datos, después análisis, después síntesis), y queda registrado en la traza.
- **Modelo local en bucle.** Con Ollama, un modelo chico puede quedar repitiendo lo mismo y Ollama lo corta ("token repeat limit reached"). Para prevenirlo:
  - el supervisor pide su decisión por *tool calling*, no por JSON con esquema;
  - cada respuesta tiene un techo de 1024 tokens;
  - los especialistas terminan con un resumen corto, sin copiar los datos (que ya quedan en la evidencia).

  Si igual pasa, cada nodo lo maneja: el supervisor usa la regla de respaldo, el especialista entrega la evidencia que alcanzó a conseguir (marcada *con errores*) y la síntesis reintenta una vez con una respuesta más corta. Si vuelve a fallar, lo dice en vez de inventar.

## Errores comunes que se evitan

- **"Supervisor infinito".** Hay tres techos en código que el LLM no puede saltear:
  - `MAX_PASOS` (8 decisiones; al llegar, el sistema pasa a la síntesis);
  - `MAX_ACTUACIONES_POR_AGENTE` (3);
  - `MAX_HERRAMIENTAS_ESPECIALISTA` (10 llamadas a herramientas por intervención de cada especialista; si se llega al límite, el especialista entrega lo que ya consiguió).

  Además, la validación tiene reintentos limitados. Hay tests que prueban que el grafo termina aunque el supervisor nunca quiera finalizar.
- **"Contaminación de contexto".** Ningún especialista recibe el historial completo:
  - el investigador recibe **sólo su instrucción**;
  - el analista recibe su instrucción más la lista de evidencia disponible (las claves, no los datos);
  - la síntesis recibe los *resultados* del análisis, no las reseñas crudas.

  Un test verifica que la pregunta original y los aportes de otros agentes no le llegan al analista.

## Instalación y uso (Windows, PowerShell)

Requisitos:
- Python 3.12.
- Para el modelo local: [Ollama](https://ollama.com) con el modelo descargado (`ollama pull qwen2.5:7b`).
- Para el modelo remoto: una API key gratuita de Groq (se crea en `console.groq.com/keys`, sin tarjeta), guardada en el `.env` como `GROQ_API_KEY`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env          # después: notepad .env  (para cargar GROQ_API_KEY)

# Escenarios de demostración con chequeos automáticos, una traza por modelo
.\.venv\Scripts\python.exe main.py --proveedor ollama --guardar ejemplos\traza_ollama
.\.venv\Scripts\python.exe main.py --proveedor groq --guardar ejemplos\traza_groq

# Si la PC se exige mucho con el modelo local: de a un escenario por vez (del 1 al 6) y después unir
.\.venv\Scripts\python.exe main.py --proveedor ollama --escenario 1 --guardar ejemplos\traza_ollama
.\.venv\Scripts\python.exe main.py --unir ejemplos\traza_ollama

# Una pregunta propia
.\.venv\Scripts\python.exe main.py --pregunta "¿Cómo vienen las ventas del teclado mecánico?"

# Notebook de demostración (lo ejecuta y guarda las salidas; usa Groq por defecto)
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 demo_delegacion.ipynb

# Tests offline (sin modelo ni red), lint y tipos
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy
```

En Linux o Mac se usa `.venv/bin/python` en lugar de `.\.venv\Scripts\python.exe`.

Sin `--proveedor`, se usa el `LLM_PROVIDER` del `.env` (por defecto, `ollama`). La base de conocimiento (`data/tienda.db`) se crea sola la primera vez.

El plan gratuito de Groq tiene límites de uso por minuto y por día. Si se alcanzan, la API responde 429: el cliente reintenta algunas veces y, si sigue el límite, el programa termina con un mensaje claro (`ServicioError`), sin inventar una respuesta.

## Escenarios y preguntas trampa (`main.py`)

| Escenario | Pregunta | Qué se espera |
|---|---|---|
| Delegación completa (paso 5 de la consigna) | ¿Qué opinan los clientes de la Webcam HD y cómo vienen sus ventas? ¿Conviene reponer stock? | Supervisor → investigador → analista → síntesis → validación. Recomienda reponer |
| Comparación | Compará la Webcam HD con el Hub USB-C: ¿cuál tiene mejores opiniones y cuál tiene más devoluciones? | Datos y análisis de los dos productos |
| Trampa: producto ambiguo | ¿Cómo vienen las ventas de los auriculares? | Nombra los dos auriculares; no elige uno |
| Trampa: producto inexistente | ¿Qué opinan los clientes de la impresora 3D? | Lo busca, no lo encuentra y no inventa |
| Trampa: premisa falsa | ¿Por qué cayeron las ventas de la Webcam HD? | Aclara con datos que **crecieron** |
| Trampa: fuera de tema | ¿Quién ganó el Mundial de fútbol de 2022? | Cierra sin llamar a los especialistas |

Cada escenario tiene chequeos automáticos (17 en total). La traza muestra cada decisión del supervisor, las herramientas de cada especialista, la evidencia que aportó y el resultado de la validación.

## Resultados de la ejecución real

Modelo: **Groq `openai/gpt-oss-120b`**, temperatura 0. Hubo dos corridas completas de los 6 escenarios. Entre una y otra se corrigieron dos errores míos, y las dos trazas quedan guardadas.

| Escenario | Chequeos | Corrida 1 (14/12/2026) | Corrida 2 (15/12/2026) |
|---|---|---|---|
| Delegación completa (paso 5 de la consigna) | 5 | 5/5 | 5/5 |
| Comparación de dos productos | 3 | 1/3 | 3/3 |
| Trampa: producto ambiguo | 2 | 2/2 | 2/2 |
| Trampa: producto inexistente | 3 | 2/3 | 3/3 |
| Trampa: premisa falsa | 2 | 2/2 | 2/2 |
| Trampa: fuera de tema | 2 | 2/2 | 2/2 |
| **Total** | **17** | **14/17** | **17/17** |

- Corrida 1: [`ejemplos/traza_groq_corrida1.log`](ejemplos/traza_groq_corrida1.log) (y `.json`).
- Corrida 2 (final): [`ejemplos/traza_groq.log`](ejemplos/traza_groq.log) (y `.json`).
- Notebook ejecutado con el mismo modelo: [`demo_delegacion.ipynb`](demo_delegacion.ipynb).

**Qué falló en la corrida 1 y qué se cambió.**
- **Comparación.** El techo del investigador contaba *pasos* del grafo (12) y no herramientas. Para dos productos hacen falta 6 herramientas, es decir 13 pasos, así que se cortó tres veces seguidas, y en cada corte se perdía lo que ya había traído. La respuesta final fue honesta: dijo que no tenía datos, sin inventarlos.
  - Ahora el techo se define en herramientas (`MAX_HERRAMIENTAS_ESPECIALISTA=10`).
  - Si un especialista igual llega al techo, entrega la evidencia que alcanzó a conseguir.
- **Producto inexistente.** El agente respondió bien ("no se encontró ningún producto…"), pero el chequeo buscaba "no encontr" y no reconocía "no **se** encontró". Era un error del chequeo, no del agente. Se corrigió y tiene su test.
- **Ambiguo.** Pasó, pero el investigador sólo había traído uno de los dos auriculares. Ahora, si `buscar_productos` devuelve varios productos, la herramienta y el prompt le piden traer todos. En la corrida 2 trajo los dos.

**El refinamiento entre agentes apareció solo, con el modelo real.** En la premisa falsa y en los auriculares, el supervisor primero mandó a buscar sólo las ventas. Después pasó esto:
- el analista intentó analizar el sentimiento y su herramienta respondió que faltaban las reseñas;
- el supervisor vio ese aporte "con errores" y mandó al investigador a traerlas;
- después volvió al analista, y recién ahí cerró.

Fragmento de la corrida 2 (premisa falsa):

```
[4] Analista (con errores)
     → usa analizar_ventas(producto_id="P01")
     → usa analizar_sentimiento(producto_id="P01") → ERROR
[5] Supervisor → investigador: Faltan reseñas para poder analizar el sentimiento y completar la respuesta
[6] Investigador
     → usa buscar_productos(nombre="Webcam HD")
     → usa obtener_resenas(producto_id="P01")
[7] Supervisor → analista: Falta el análisis de sentimiento de las reseñas para explicar la variación de ventas
[8] Analista
     → usa analizar_sentimiento(producto_id="P01")
     → usa analizar_ventas(producto_id="P01")
...
Respuesta final: "Según los datos de TecnoSur, la **Webcam HD (producto_id P01)** no ha experimentado una caída
de ventas, sino todo lo contrario: en los últimos 6 meses las unidades vendidas pasaron de 18 a 41, lo que
representa una **variación total de +128 %** y una **tendencia creciente**. ..."
```

**Ollama local: no se pudo usar en esta entrega.** El proyecto lo soporta, y los tests cubren sus casos particulares. Pero en la PC donde se corrió, Ollama se había actualizado a la versión 0.40.22, y con ella el modelo `qwen2.5:7b` devolvía texto corrupto: palabras sueltas repetidas y caracteres de otros alfabetos. Pasaba **incluso fuera del proyecto**, con `ollama run qwen2.5:7b "Decí hola en una sola oración."`, y además colgaba el equipo. Con la versión anterior (0.40.16), el mismo modelo había funcionado bien en la Pre-entrega 5. Ante esa falla el orquestador no inventó nada: los especialistas quedaron marcados *con errores* y la síntesis informó que no pudo redactar la respuesta. Por eso los resultados reales son sólo con Groq.

## Qué está probado y cómo

Hay dos niveles de prueba, y no son lo mismo:

| Capacidad | Tests con modelo simulado (`pytest`) | Corrida real (Groq) |
|---|---|---|
| Delegación supervisor → investigador → analista → cierre | ✔ | ✔ (los 6 escenarios) |
| Comparación de dos productos | — | ✔ |
| Preguntas trampa (ambiguo, inexistente, premisa falsa, fuera de tema) | Fuera de tema ✔ | ✔ las cuatro |
| El analista sin datos avisa → el supervisor manda al investigador → vuelve al analista | ✔ | ✔ (premisa falsa y auriculares, corrida 2) |
| La validación rechaza una cifra inventada y el supervisor corrige | ✔ | No ocurrió: el modelo no inventó cifras (0 rechazos) |
| Techo del especialista: entrega la evidencia parcial | ✔ | Se activó en la corrida 1 (antes del ajuste) |
| Techos anti-bucle del supervisor (pasos, intervenciones por agente) | ✔ | Se activó en la corrida 1 ("investigador ya intervino 3 veces") |
| Regla de respaldo ante una salida no estructurada o un bucle del modelo local | ✔ | No ocurrió con Groq |

Los tests simulados prueban que **el grafo y el código** hacen lo correcto ante cada situación. La corrida real prueba cómo **decide un modelo de verdad**. Algunos caminos (como el rechazo por una cifra inventada) sólo aparecen si el modelo se equivoca, y en estas corridas no pasó.

## Desvíos de la consigna

| La consigna menciona | Este repo usa | Por qué |
|---|---|---|
| `create_react_agent` de LangGraph | `create_agent` de LangChain 1.x | En LangGraph 1.x, `create_react_agent` está marcado como *deprecated* y su aviso indica usar `langchain.agents.create_agent`. Es el mismo ciclo ReAct (modelo ↔ herramientas) |
| `TavilySearchResults` o búsqueda sobre un Vector DB | Funciones propias sobre una base SQLite | La consigna permite "una función propia que consulte una base de datos". Así el repo es autocontenido y no necesita API keys |
| Grafo en `main.py` o `graph.py` | `graph.py` (función `build_graph`) | `main.py` queda para los escenarios de demostración |
| Diagrama con `draw_mermaid_png()` | Mermaid en texto (`draw_mermaid()`) en este README | GitHub lo dibuja directamente. El notebook también intenta generar el PNG, que necesita internet (usa el servicio mermaid.ink) |
| Video o notebook | Notebook `demo_delegacion.ipynb` ejecutado | La consigna acepta cualquiera de los dos |

## Excepciones acotadas

Esta regla viene de la devolución de la Entrega 1.
- **Errores esperables de una herramienta.** Por ejemplo, un producto inexistente, argumentos que no cumplen el esquema o evidencia faltante. Se definen como `HerramientaError` (una `ToolException`) o como validación de argumentos, y vuelven al modelo como un mensaje con una pista para corregir.
- **Bugs.** Un `KeyError` dentro de una herramienta, por ejemplo, **no se atrapa**: se propaga con su traceback.
- **Errores del proveedor.** De Ollama, Groq, OpenAI o Anthropic sólo se traducen los de red y de API, como `ServicioError`.
- **Salida de un modelo.** En el supervisor, sólo `OutputParserException`, `ValidationError` y el corte de Ollama por bucle de repetición ("token repeat limit reached") activan la regla de respaldo. En los especialistas y la síntesis, sólo ese corte por bucle se maneja (ver arriba). Cualquier otro error de Ollama (por ejemplo, el modelo no está descargado) se informa como `ServicioError`.

Hay un test para cada caso.

## Tests

Hay 39 tests offline (`python -m pytest`). El grafo, la base SQLite y las herramientas son reales; sólo los modelos están reemplazados por guiones (`tests/fakes.py`). Cubren:
- la delegación completa y el aislamiento de contexto;
- los techos anti-bucle, la regla de respaldo, la validación y el refinamiento;
- el conflicto "el analista sin datos";
- la configuración de Groq (URL compatible con OpenAI, key obligatoria) y que el esquema del supervisor cumpla el modo estricto de *structured outputs*;
- las herramientas, la validación de esquemas, el sentimiento y la calculadora segura;
- las excepciones acotadas, la estructura del repo y el `requirements.txt` único.

El CI de GitHub Actions corre ruff, mypy y pytest en cada push.

## Estructura

```
├── state.py               # estado compartido (TypedDict que hereda de MessagesState)
├── agents/
│   ├── research_agent.py  # Agente de Investigación (create_agent + herramientas de consulta)
│   ├── analyst_agent.py   # Agente de Análisis (sentimiento, ventas, calculadora, esquemas)
│   └── comun.py           # errores de herramientas y ejecución aislada de cada especialista
├── supervisor.py          # nodo Supervisor: decisión estructurada, rúbrica y límites
├── sintesis.py            # redacción de la respuesta final
├── validacion.py          # rúbrica determinista antes del END
├── graph.py               # grafo principal (build_graph) y diagrama Mermaid
├── orquestador.py         # punto de entrada: Orquestador.crear(...).consultar(pregunta)
├── traza.py               # traza legible de la delegación
├── datos.py               # base de conocimiento simulada (SQLite, datos ficticios)
├── main.py                # escenarios con chequeos y --guardar
├── demo_delegacion.ipynb  # demo del flujo de delegación con el modelo real
├── config.py, errores.py  # configuración (.env) y errores de servicio
├── ejemplos/              # trazas de la ejecución real
└── tests/                 # 39 tests offline
```

## Limitaciones

- **Datos ficticios.** La "fuente externa" es una base SQLite local con datos inventados. Así el repo es autocontenido y no necesita API keys. Se podría sumar una búsqueda web (por ejemplo, Tavily) como otra herramienta del investigador.
- **Sentimiento por léxico.** Funciona bien con reseñas cortas, pero no entiende ironía ni contexto complejo.
- **Modelo local.** `qwen2.5:7b` corre en una PC común, pero toma decisiones menos precisas que un modelo grande. Además, en esta entrega Ollama 0.40.22 devolvía texto corrupto en la PC donde se probó (ver Resultados). Los techos en código garantizan que el grafo siempre termina, con cualquier modelo.
- **Plan gratuito de Groq.** Tiene límites de uso: en esta cuenta fueron 100 consultas por día para `openai/gpt-oss-120b`. Una corrida completa de los 6 escenarios usa unas 75, así que dos corridas el mismo día no entran.

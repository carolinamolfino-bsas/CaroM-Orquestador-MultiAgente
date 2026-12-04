"""Nodo Supervisor: el router inteligente y controlador de flujo (topología jerárquica).

En cada turno responde "dada la conversación actual, ¿quién debe intervenir
ahora o es momento de finalizar?" con una salida ESTRUCTURADA
(`DecisionSupervisor`, validada con Pydantic) que se mapea a los nombres de los
nodos del grafo. La arista condicional usa `ruta_supervisor`, cuyo retorno es un
`Literal` con los destinos posibles.

Su prompt incluye la RÚBRICA DE SUFICIENCIA: sólo finaliza cuando cada parte de
la pregunta tiene datos del investigador y análisis del analista. Además hay
reglas deterministas que el LLM no puede saltear (error común "Supervisor
infinito"):
- límite de pasos (`max_pasos`): al llegar, va directo a la síntesis;
- límite de intervenciones por especialista (`max_actuaciones_por_agente`).
Si el modelo devuelve una salida que no cumple el esquema (o el modelo local
entra en un bucle de repetición), se decide con una regla de respaldo
(datos → análisis → síntesis) y queda registrado.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from ollama import ResponseError
from pydantic import BaseModel, Field, ValidationError

from config import Settings
from errores import es_bucle_del_modelo
from state import Contribucion, Destino, EstadoOrquestador, veces_que_actuo

PROMPT_SUPERVISOR = """Sos el Supervisor de un equipo de análisis de TecnoSur, una tienda de accesorios de computación.
Dada la conversación actual, decidí quién debe intervenir ahora o si es momento de finalizar.

Equipo:
- investigador: trae datos de la base de la tienda (productos, reseñas de clientes, ventas, devoluciones, stock).
  Es el ÚNICO que consulta la base.
- analista: procesa la evidencia que ya trajo el investigador (sentimiento de reseñas, tendencia de ventas,
  devoluciones, cobertura de stock, cálculos). No consulta la base.
- FINALIZAR: pasa a la síntesis de la respuesta final.

Reglas:
1. Si la pregunta NO es sobre productos, reseñas, ventas o stock de TecnoSur: FINALIZAR (sin especialistas).
2. Primero los datos: si falta evidencia de algún producto de la pregunta, elegí investigador.
3. Después el análisis: si hay datos (obtener_resenas / obtener_ventas) sin su análisis
   (analizar_sentimiento / analizar_ventas), elegí analista.
4. Si un especialista informó un error o que falta un dato, mandá a refinar al que corresponde,
   con una instrucción que diga exactamente qué falta.
5. Si el producto no existe, o la búsqueda devolvió varios productos y la pregunta no permite elegir: FINALIZAR
   (la síntesis lo explica o pide aclaración).

Rúbrica de suficiencia (FINALIZAR sólo si se cumple todo):
- cada producto de la pregunta tiene evidencia del investigador;
- cada aspecto que la pregunta pide interpretar (opiniones, ventas, devoluciones, stock) tiene análisis del analista;
- no queda ningún error de un especialista sin resolver;
- si la validación hizo observaciones, ya se corrigió lo que pedía.

La "instruccion" para el especialista debe ser concreta y autosuficiente: nombre del producto
(y producto_id si ya se conoce) y qué traer o calcular. Si elegís FINALIZAR, dejala vacía."""


class DecisionSupervisor(BaseModel):
    """Salida estructurada del supervisor."""

    siguiente: Literal["investigador", "analista", "FINALIZAR"] = Field(
        description="Quién interviene ahora, o FINALIZAR para pasar a la respuesta final")
    # Sin valores por defecto: el "modo estricto" de structured outputs (OpenAI/Groq)
    # exige que todos los campos sean obligatorios. Con FINALIZAR, instruccion va vacía.
    instruccion: str = Field(description="Tarea concreta para el especialista elegido ('' si FINALIZAR)")
    motivo: str = Field(description="Por qué, en una oración")


A_NODO: dict[str, Destino] = {"investigador": "investigador", "analista": "analista",
                              "FINALIZAR": "sintesis"}


def describir_evidencia(evidencia: dict[str, Any]) -> list[str]:
    """Lista compacta de la evidencia disponible (clave + producto), sin volcar los datos."""
    lineas = []
    for clave, datos in evidencia.items():
        if isinstance(datos, dict) and "productos" in datos:
            nombres = ", ".join(f"{p['nombre']} ({p['producto_id']})" for p in datos["productos"])
            lineas.append(f"- {clave}: {datos['cantidad']} resultado(s): {nombres}")
        elif isinstance(datos, dict) and "producto" in datos:
            lineas.append(f"- {clave}: {datos['producto']}")
        else:
            lineas.append(f"- {clave}")
    return lineas


def contexto_supervisor(state: EstadoOrquestador, settings: Settings) -> str:
    aportes = [
        f"- {c.agente}{'' if c.ok else ' (CON ERRORES)'}: {c.contenido}"
        for c in state["contribuciones"] if c.agente in ("investigador", "analista")
    ]
    partes = [
        f"Pregunta del usuario: {state['pregunta']}",
        f"Pasos usados: {state['pasos']} de {settings.max_pasos}.",
        "Aportes de los especialistas:\n" + ("\n".join(aportes) if aportes else "(ninguno todavía)"),
        "Evidencia disponible:\n" + ("\n".join(describir_evidencia(state["evidencia"])) or "(ninguna)"),
    ]
    if state.get("observaciones"):
        partes.append(f"Observaciones de la validación (corregir): {state['observaciones']}")
    partes.append("Decidí el próximo paso.")
    return "\n\n".join(partes)


def decision_de_respaldo(state: EstadoOrquestador) -> DecisionSupervisor:
    """Regla fija para cuando la salida del modelo no cumple el esquema."""
    evidencia = state["evidencia"]
    datos = [k for k in evidencia if k.startswith(("obtener_resenas:", "obtener_ventas:"))]
    if not datos:
        return DecisionSupervisor(
            siguiente="investigador", motivo="regla de respaldo: no hay datos todavía",
            instruccion=f"Buscá los productos mencionados en: \"{state['pregunta']}\" y traé reseñas y ventas.")
    pendientes = [k.split(":")[1] for k in datos
                  if f"{'analizar_sentimiento' if k.startswith('obtener_resenas') else 'analizar_ventas'}:"
                     f"{k.split(':')[1]}" not in evidencia]
    if pendientes:
        ids = ", ".join(sorted(set(pendientes)))
        return DecisionSupervisor(siguiente="analista", motivo="regla de respaldo: hay datos sin analizar",
                                  instruccion=f"Analizá las reseñas y las ventas de {ids}.")
    return DecisionSupervisor(siguiente="FINALIZAR", instruccion="",
                              motivo="regla de respaldo: datos y análisis completos")


def decisor_estructurado(llm: BaseChatModel) -> Any:
    """Salida estructurada del supervisor.

    Con Ollama se pide por *tool calling* (el mismo mecanismo que usan los especialistas),
    porque el modo JSON con esquema puede hacer que un modelo chico entre en un bucle
    repitiendo tokens. Con OpenAI/Groq se usa el modo JSON estricto.
    """
    if type(llm).__name__ == "ChatOllama":
        return llm.with_structured_output(DecisionSupervisor, method="function_calling")
    return llm.with_structured_output(DecisionSupervisor)


def crear_nodo_supervisor(llm: BaseChatModel, settings: Settings) -> Any:
    async def supervisor(state: EstadoOrquestador) -> dict:
        if state["pasos"] >= settings.max_pasos:
            decision = DecisionSupervisor(
                siguiente="FINALIZAR", instruccion="", motivo=f"se alcanzó el límite de {settings.max_pasos} pasos")
        else:
            mensajes = [SystemMessage(PROMPT_SUPERVISOR), HumanMessage(contexto_supervisor(state, settings))]
            try:
                salida = await decisor_estructurado(llm).ainvoke(mensajes)
                decision = (salida if isinstance(salida, DecisionSupervisor)
                            else DecisionSupervisor.model_validate(salida))
            except (OutputParserException, ValidationError):
                decision = decision_de_respaldo(state)
            except ResponseError as e:
                if not es_bucle_del_modelo(e):
                    raise  # Ollama caído, modelo inexistente, etc.: es un error del servicio
                decision = decision_de_respaldo(state)
            destino = A_NODO[decision.siguiente]
            if destino != "sintesis" and \
                    veces_que_actuo(state["contribuciones"], destino) >= settings.max_actuaciones_por_agente:
                decision = DecisionSupervisor(
                    siguiente="FINALIZAR", instruccion="",
                    motivo=f"{destino} ya intervino {settings.max_actuaciones_por_agente} veces "
                           f"(pedía: {decision.motivo or decision.instruccion})")
        destino = A_NODO[decision.siguiente]
        instruccion = decision.instruccion.strip() if destino != "sintesis" else ""
        if destino != "sintesis" and not instruccion:
            instruccion = f"Resolvé tu parte de esta pregunta: \"{state['pregunta']}\""
        return {
            "next_agent": destino,
            "instruccion": instruccion,
            "pasos": 1,
            "contribuciones": [Contribucion(agente="supervisor", instruccion=instruccion,
                                            contenido=f"→ {destino}" + (f": {decision.motivo}" if decision.motivo else ""))],
        }

    return supervisor


def ruta_supervisor(state: EstadoOrquestador) -> Literal["investigador", "analista", "sintesis"]:
    """Arista condicional: el retorno Literal le dice a LangGraph los destinos posibles."""
    return state["next_agent"]

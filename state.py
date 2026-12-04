"""Estado compartido del orquestador (el "pizarrón" que leen y escriben todos los nodos).

Requisito 3 de la consigna: rastrear QUÉ agente aportó QUÉ información, sin
perder contexto entre nodos asíncronos. Para eso:

- `contribuciones`: registro ordenado de cada intervención (quién, con qué
  instrucción, qué herramientas usó, qué concluyó y qué evidencia dejó).
  Reducer `operator.add`: cada nodo AGREGA su aporte; nadie pisa el de otro.
- `evidencia`: los datos que devolvieron las HERRAMIENTAS (no lo que "dice" el
  LLM), indexados por clave ("obtener_resenas:P01", "analizar_ventas:P01"...).
  Es la única fuente de verdad: la síntesis y la validación se apoyan en ella.
  Reducer `fusionar_evidencia`: suma claves nuevas; si un especialista refina
  un dato, la versión nueva reemplaza a la anterior (el historial queda en
  `contribuciones`).
- `pasos` e `intentos_validacion`: contadores para cortar bucles
  (error común "Supervisor infinito").

Los nodos nunca mutan el estado: devuelven un diccionario con lo que agregan.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

Especialista = Literal["investigador", "analista"]
Destino = Literal["investigador", "analista", "sintesis"]
Autor = Literal["supervisor", "investigador", "analista", "sintesis", "validacion"]


class Contribucion(BaseModel):
    """Un aporte al estado compartido: quién hizo qué y con qué resultado."""

    agente: Autor
    instruccion: str = ""
    contenido: str
    herramientas: list[str] = Field(default_factory=list)
    evidencia: list[str] = Field(default_factory=list, description="Claves de evidencia que aportó")
    ok: bool = True


def fusionar_evidencia(actual: dict[str, Any] | None, nueva: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer de `evidencia`: agrega claves nuevas y reemplaza las refinadas."""
    return {**(actual or {}), **(nueva or {})}


class EstadoOrquestador(MessagesState):
    """TypedDict que hereda de MessagesState (paso sugerido 1 de la consigna).

    `messages` (reducer add_messages) guarda la conversación visible: la
    pregunta del usuario, el resumen de cada especialista y la respuesta final.
    """

    pregunta: str
    next_agent: Destino                 # decisión del supervisor (arista condicional)
    instruccion: str                    # tarea concreta para el especialista elegido
    task_completed: bool                # lo marca la validación cuando la rúbrica se cumple
    contribuciones: Annotated[list[Contribucion], operator.add]
    evidencia: Annotated[dict[str, Any], fusionar_evidencia]
    pasos: Annotated[int, operator.add]                 # decisiones del supervisor
    intentos_validacion: Annotated[int, operator.add]   # síntesis rechazadas por la rúbrica
    observaciones: str                  # lo que la validación pide corregir
    respuesta_final: str


def estado_inicial(pregunta: str) -> dict[str, Any]:
    """Estado de arranque para una pregunta nueva."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(pregunta)],
        "pregunta": pregunta,
        "instruccion": "",
        "task_completed": False,
        "contribuciones": [],
        "evidencia": {},
        "pasos": 0,
        "intentos_validacion": 0,
        "observaciones": "",
        "respuesta_final": "",
    }


def veces_que_actuo(contribuciones: list[Contribucion], agente: Autor) -> int:
    return sum(1 for c in contribuciones if c.agente == agente)

"""Grafo principal del orquestador multi-agente (topología jerárquica con supervisor).

    START → supervisor ─┬─→ investigador ─→ supervisor
                        ├─→ analista ─────→ supervisor
                        └─→ sintesis → validacion ─┬─→ END
                                                   └─→ supervisor (refinar)

- `supervisor` decide (salida estructurada + arista condicional con retorno Literal).
- `investigador` y `analista` son agentes ReAct con herramientas acotadas
  (carpeta agents/). Cada uno recibe SOLO su instrucción y el contexto mínimo.
- `sintesis` redacta la respuesta; `validacion` aplica la rúbrica antes del END.

Para ver el diagrama: `python graph.py` (imprime el Mermaid que está en el README).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.analyst_agent import crear_analista
from agents.comun import ResultadoEspecialista, ejecutar_especialista
from agents.research_agent import crear_investigador
from config import Settings
from datos import TiendaDB
from sintesis import crear_nodo_sintesis
from state import Contribucion, Especialista, EstadoOrquestador
from supervisor import crear_nodo_supervisor, describir_evidencia, ruta_supervisor
from validacion import crear_nodo_validacion, ruta_validacion


@dataclass
class Modelos:
    """Modelo de cada rol. En la práctica es el mismo LLM con prompts distintos."""

    supervisor: BaseChatModel
    investigador: BaseChatModel
    analista: BaseChatModel
    sintesis: BaseChatModel

    @classmethod
    def uno_para_todos(cls, llm: BaseChatModel) -> Modelos:
        return cls(supervisor=llm, investigador=llm, analista=llm, sintesis=llm)


def contribucion_de(agente: Especialista, instruccion: str, resultado: ResultadoEspecialista) -> dict:
    """Lo que un especialista escribe en el estado compartido."""
    contenido = resultado.resumen
    if resultado.errores:
        contenido += " | Errores de herramientas: " + " / ".join(resultado.errores)
    return {
        "contribuciones": [Contribucion(
            agente=agente, instruccion=instruccion, contenido=contenido,
            herramientas=resultado.herramientas, evidencia=list(resultado.evidencia),
            ok=resultado.completo and not resultado.errores)],
        "evidencia": resultado.evidencia,
        "messages": [AIMessage(resultado.resumen, name=agente)],
    }


def instruccion_para_analista(instruccion: str, evidencia: dict[str, Any]) -> str:
    """Al analista le llega su tarea + qué evidencia hay (no el historial completo)."""
    disponible = "\n".join(describir_evidencia(evidencia)) or "(ninguna: avisá que faltan datos)"
    return f"{instruccion}\n\nEvidencia compartida disponible:\n{disponible}"


def build_graph(modelos: Modelos, db: TiendaDB, settings: Settings) -> CompiledStateGraph:
    """Cadena principal del sistema: arma y compila el StateGraph."""

    async def investigador(state: EstadoOrquestador) -> dict:
        agente = crear_investigador(modelos.investigador, db)
        resultado = await ejecutar_especialista(agente, state["instruccion"],
                                                settings.recursion_limit_especialista)
        return contribucion_de("investigador", state["instruccion"], resultado)

    async def analista(state: EstadoOrquestador) -> dict:
        agente = crear_analista(modelos.analista, state["evidencia"])
        instruccion = instruccion_para_analista(state["instruccion"], state["evidencia"])
        resultado = await ejecutar_especialista(agente, instruccion, settings.recursion_limit_especialista)
        return contribucion_de("analista", state["instruccion"], resultado)

    grafo = StateGraph(EstadoOrquestador)
    grafo.add_node("supervisor", crear_nodo_supervisor(modelos.supervisor, settings))
    grafo.add_node("investigador", investigador)
    grafo.add_node("analista", analista)
    grafo.add_node("sintesis", crear_nodo_sintesis(modelos.sintesis))
    grafo.add_node("validacion", crear_nodo_validacion(settings))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", ruta_supervisor)    # Literal → investigador | analista | sintesis
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintesis", "validacion")
    grafo.add_conditional_edges("validacion", ruta_validacion)    # Literal → supervisor | END
    return grafo.compile(name="orquestador")


def mermaid() -> str:
    """Diagrama Mermaid del grafo (no llama a ningún modelo)."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    falso = FakeListChatModel(responses=["-"])
    grafo = build_graph(Modelos.uno_para_todos(falso), TiendaDB("data/tienda.db"), Settings(modelo="-"))
    return grafo.get_graph().draw_mermaid()


if __name__ == "__main__":
    print(mermaid())

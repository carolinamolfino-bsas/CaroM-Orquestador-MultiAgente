"""Piezas comunes de los especialistas: errores de herramientas y ejecución del ciclo ReAct.

Cada especialista es un agente ReAct (`create_agent` de LangChain 1.x, el
sucesor de `create_react_agent` de LangGraph) con herramientas acotadas. Acá
está lo que comparten:

- `HerramientaError`: error ESPERABLE de una herramienta (producto inexistente,
  falta un dato). Vuelve al modelo como mensaje con una pista, para que corrija.
  Un bug (KeyError, TypeError...) NO se atrapa: se propaga con su traceback.
- `ejecutar_especialista`: corre el agente SOLO con su instrucción (no con todo
  el historial: error común "contaminación de contexto") y separa lo que
  devolvieron las herramientas (evidencia) de lo que concluyó el modelo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.errors import GraphRecursionError
from ollama import ResponseError

from datos import normalizar
from errores import es_bucle_del_modelo


class HerramientaError(ToolException):
    """Error esperable de una herramienta; el mensaje le dice al modelo cómo seguir."""


def manejar_error_herramienta(e: ToolException) -> str:
    """Convierte SOLO errores esperables de herramientas en un mensaje para el modelo."""
    return f"ERROR: {e}"


def manejar_argumentos_invalidos(e: Any) -> str:
    """Argumentos que no cumplen el esquema (ej. producto_id='webcam'): el modelo puede corregirlos."""
    detalle = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
    return f"ERROR: argumentos inválidos ({detalle}). Revisá el formato y reintentá."


def preparar(herramientas: list[BaseTool]) -> list[BaseTool]:
    """Hace que cada herramienta devuelva sus errores ESPERABLES al modelo (y no corte el grafo)."""
    for herramienta in herramientas:
        herramienta.handle_tool_error = manejar_error_herramienta
        herramienta.handle_validation_error = manejar_argumentos_invalidos
    return herramientas


def a_json(datos: Any) -> str:
    return json.dumps(datos, ensure_ascii=False)


def formatear_llamada(nombre: str, args: dict[str, Any]) -> str:
    argumentos = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
    return f"{nombre}({argumentos})"


def clave_evidencia(nombre: str, args: dict[str, Any], datos: Any) -> str:
    """Clave estable para la evidencia: herramienta + producto (o la consulta)."""
    if isinstance(datos, dict) and datos.get("producto_id"):
        return f"{nombre}:{datos['producto_id']}"
    if "nombre" in args:
        return f"{nombre}:{normalizar(str(args['nombre']))}"
    if "expresion" in args:
        return f"{nombre}:{args['expresion']}"
    return nombre


@dataclass
class ResultadoEspecialista:
    """Lo que deja un especialista: su conclusión, sus llamadas y la evidencia de las herramientas."""

    resumen: str
    herramientas: list[str] = field(default_factory=list)
    evidencia: dict[str, Any] = field(default_factory=dict)
    errores: list[str] = field(default_factory=list)
    completo: bool = True


def extraer_resultado(mensajes: list[BaseMessage]) -> ResultadoEspecialista:
    """Separa evidencia (salida de herramientas) de la conclusión del modelo."""
    pedidas: dict[str, tuple[str, dict[str, Any]]] = {}
    llamadas: list[str] = []
    evidencia: dict[str, Any] = {}
    errores: list[str] = []
    for mensaje in mensajes:
        if isinstance(mensaje, AIMessage):
            for tc in mensaje.tool_calls:
                pedidas[tc["id"] or ""] = (tc["name"], tc["args"])
        elif isinstance(mensaje, ToolMessage):
            nombre, args = pedidas.get(mensaje.tool_call_id, (mensaje.name or "?", {}))
            texto = str(mensaje.content)
            if mensaje.status == "error" or texto.startswith("ERROR"):
                llamadas.append(f"{formatear_llamada(nombre, args)} → ERROR")
                errores.append(texto)
                continue
            llamadas.append(formatear_llamada(nombre, args))
            try:
                datos = json.loads(texto)
            except json.JSONDecodeError:
                datos = texto
            evidencia[clave_evidencia(nombre, args, datos)] = datos
    finales = [m for m in mensajes if isinstance(m, AIMessage) and not m.tool_calls]
    resumen = str(finales[-1].content).strip() if finales else ""
    return ResultadoEspecialista(resumen=resumen or "(sin conclusión)", herramientas=llamadas,
                                 evidencia=evidencia, errores=errores)


async def ejecutar_especialista(agente: Any, instruccion: str, recursion_limit: int) -> ResultadoEspecialista:
    """Corre un especialista con SOLO su instrucción y devuelve su resultado."""
    entrada = {"messages": [HumanMessage(instruccion)]}
    config = {"recursion_limit": recursion_limit}
    mensajes: list[BaseMessage] = []
    try:
        # stream_mode="values" entrega el estado después de cada paso: si se corta por el
        # techo, no se pierde lo que el especialista ya había conseguido.
        async for estado in agente.astream(entrada, config=config, stream_mode="values"):
            mensajes = estado["messages"]
    except ResponseError as e:
        if not es_bucle_del_modelo(e):
            raise  # Ollama caído, modelo inexistente...: error del servicio
        parcial = extraer_resultado(mensajes)
        conseguido = ", ".join(parcial.evidencia) or "nada"
        parcial.resumen = ("El modelo entró en un bucle de repetición y Ollama lo cortó. "
                           f"Evidencia que alcanzó a conseguir: {conseguido}.")
        parcial.completo = False
        return parcial
    except GraphRecursionError:
        parcial = extraer_resultado(mensajes)
        conseguido = ", ".join(parcial.evidencia) or "nada"
        parcial.resumen = (f"Se cortó al llegar a su límite de pasos ({recursion_limit}). "
                           f"Evidencia que alcanzó a conseguir: {conseguido}.")
        parcial.completo = False
        return parcial
    return extraer_resultado(mensajes)

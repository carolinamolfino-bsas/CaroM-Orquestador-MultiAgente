"""Nodo de Síntesis: redacta la respuesta final con lo que aportaron los especialistas.

Recibe sólo lo necesario (error común "contaminación de contexto"): la pregunta,
las conclusiones de cada especialista y los RESULTADOS de las herramientas de
análisis. Los datos crudos (todas las reseñas, por ejemplo) sólo se incluyen si
no llegaron a analizarse.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from ollama import ResponseError

from errores import es_bucle_del_modelo
from state import Contribucion, EstadoOrquestador

PROMPT_SINTESIS = """Sos el redactor final del equipo de análisis de TecnoSur, una tienda de accesorios de computación.
Respondé la pregunta del usuario en español, en un párrafo breve y claro (o una lista corta si compara productos),
usando SOLO la evidencia y las conclusiones de los especialistas que se te pasan.

- Copiá las cifras tal cual aparecen en la evidencia. No hagas cuentas nuevas ni redondees distinto.
- Precios en pesos con punto de miles ($6.200). Porcentajes como en la evidencia (75 %).
- Si un producto no existe en la tienda, decilo y no inventes datos.
- Si la búsqueda encontró varios productos y no se analizaron, preguntá a cuál se refiere nombrando cada uno.
- Si la pregunta parte de una premisa falsa, aclaralo con los datos.
- Si la pregunta no es sobre productos, reseñas, ventas o stock de TecnoSur, decí que sólo podés ayudar con eso.
- Si te pasan observaciones de una validación anterior, corregí exactamente eso."""


def evidencia_para_sintesis(evidencia: dict[str, Any]) -> dict[str, Any]:
    """Resultados de análisis + búsquedas; los datos crudos sólo si no fueron analizados."""
    seleccion: dict[str, Any] = {}
    for clave, datos in evidencia.items():
        tipo, _, pid = clave.partition(":")
        analizado = (tipo == "obtener_resenas" and f"analizar_sentimiento:{pid}" in evidencia) or \
                    (tipo == "obtener_ventas" and f"analizar_ventas:{pid}" in evidencia)
        if not analizado:
            seleccion[clave] = datos
    return seleccion


def contexto_sintesis(state: EstadoOrquestador) -> str:
    conclusiones = [f"- {c.agente}: {c.contenido}" for c in state["contribuciones"]
                    if c.agente in ("investigador", "analista")]
    partes = [
        f"Pregunta del usuario: {state['pregunta']}",
        "Conclusiones de los especialistas:\n" + ("\n".join(conclusiones) or "(no intervino ningún especialista)"),
        "Evidencia (resultados de las herramientas):\n"
        + json.dumps(evidencia_para_sintesis(state["evidencia"]), ensure_ascii=False, indent=1),
    ]
    if state.get("observaciones"):
        partes.append(f"Observaciones de la validación anterior (corregir): {state['observaciones']}")
    return "\n\n".join(partes)


def crear_nodo_sintesis(llm: BaseChatModel) -> Any:
    async def sintesis(state: EstadoOrquestador) -> dict:
        mensajes = [SystemMessage(PROMPT_SINTESIS), HumanMessage(contexto_sintesis(state))]
        try:
            texto = str((await llm.ainvoke(mensajes)).content).strip()
        except ResponseError as e:
            if not es_bucle_del_modelo(e):
                raise
            # El modelo local entró en un bucle: un reintento pidiendo una respuesta corta.
            mensajes[0] = SystemMessage(PROMPT_SINTESIS + "\nRespondé en un solo párrafo de 80 palabras como máximo.")
            try:
                texto = str((await llm.ainvoke(mensajes)).content).strip()
            except ResponseError as e2:
                if not es_bucle_del_modelo(e2):
                    raise
                texto = "No pude redactar la respuesta: el modelo local entró en un bucle de repetición."
        return {
            "respuesta_final": texto,
            "messages": [AIMessage(texto, name="sintesis")],
            "contribuciones": [Contribucion(agente="sintesis", contenido=texto)],
        }

    return sintesis

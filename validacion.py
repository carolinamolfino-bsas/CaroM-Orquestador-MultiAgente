"""Nodo de Validación: rúbrica DETERMINISTA sobre la respuesta antes de dar el END.

Requisito 4 de la consigna ("el supervisor debe decidir si la tarea está
completa o si algún especialista debe refinar su output") e instrucción 4
("un nodo de Validation ... antes de dar el END"). La rúbrica no usa el LLM, así
que no se "convence" con una respuesta bien escrita:

1. No vacía.
2. Análisis completo: cada dato que trajo el investigador (reseñas o ventas de
   un producto) tiene su análisis del analista.
3. Cifras verificables: cada número de la respuesta aparece en la evidencia de
   las herramientas (o en la pregunta). Detecta números inventados o mal
   copiados por el LLM: es la forma de resolver conflictos entre lo que "dice"
   un agente y lo que devolvieron los datos (gana la evidencia).

Si falla, vuelve al supervisor con observaciones (refinar). Después de
`max_reintentos_validacion` rechazos, cierra igual pero agrega un aviso visible:
nunca entrega como válida una respuesta que no pasó la rúbrica.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal

from config import Settings
from state import Contribucion, EstadoOrquestador

# Números en formato argentino ($14.500 / 4,2 / 41,5 %) o con punto decimal (4.5).
_NUMERO = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?")
PEQUENOS_PERMITIDOS = 12   # conteos y meses ("3 reseñas", "6 meses") no se exigen en la evidencia


def leer_numero(texto: str) -> float:
    """'$14.500' -> 14500, '4,2' -> 4.2, '4.5' -> 4.5, '1.234,5' -> 1234.5."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", texto):
        return float(texto.replace(".", "").replace(",", "."))
    return float(texto.replace(",", "."))


def numeros_en_texto(texto: str) -> list[float]:
    return [leer_numero(m) for m in _NUMERO.findall(texto)]


def numeros_en_datos(datos: Any) -> Iterable[float]:
    """Todos los números de la evidencia (también los que aparecen dentro de textos y fechas)."""
    if isinstance(datos, bool) or datos is None:
        return
    if isinstance(datos, int | float):
        yield float(datos)
    elif isinstance(datos, str):
        yield from numeros_en_texto(datos)
        yield from (float(n) for n in re.findall(r"\d+", datos))
    elif isinstance(datos, dict):
        for valor in datos.values():
            yield from numeros_en_datos(valor)
    elif isinstance(datos, list | tuple):
        for valor in datos:
            yield from numeros_en_datos(valor)


def es_verificable(numero: float, conocidos: set[float]) -> bool:
    if numero.is_integer() and 0 <= numero <= PEQUENOS_PERMITIDOS:
        return True
    return any(abs(numero - v) < 0.051 or (numero.is_integer() and round(v) == numero) for v in conocidos)


def cifras_no_verificables(respuesta: str, evidencia: dict[str, Any], pregunta: str) -> list[str]:
    conocidos = set(numeros_en_datos(evidencia)) | set(numeros_en_texto(pregunta))
    return [m for m in _NUMERO.findall(respuesta) if not es_verificable(leer_numero(m), conocidos)]


def analisis_faltantes(evidencia: dict[str, Any]) -> list[str]:
    faltan = []
    for clave, datos in evidencia.items():
        tipo, _, pid = clave.partition(":")
        nombre = datos.get("producto", pid) if isinstance(datos, dict) else pid
        if tipo == "obtener_resenas" and f"analizar_sentimiento:{pid}" not in evidencia:
            faltan.append(f"falta el análisis de sentimiento de {nombre} ({pid})")
        if tipo == "obtener_ventas" and f"analizar_ventas:{pid}" not in evidencia:
            faltan.append(f"falta el análisis de ventas de {nombre} ({pid})")
    return faltan


def evaluar_rubrica(respuesta: str, evidencia: dict[str, Any], pregunta: str) -> list[str]:
    """Devuelve la lista de problemas (vacía si la respuesta cumple la rúbrica)."""
    if not respuesta.strip():
        return ["la respuesta está vacía"]
    problemas = analisis_faltantes(evidencia)
    if dudosas := cifras_no_verificables(respuesta, evidencia, pregunta):
        problemas.append(f"cifras que no están en la evidencia: {', '.join(dudosas)}")
    return problemas


def crear_nodo_validacion(settings: Settings) -> Any:
    async def validacion(state: EstadoOrquestador) -> dict:
        problemas = evaluar_rubrica(state["respuesta_final"], state["evidencia"], state["pregunta"])
        if not problemas:
            return {"task_completed": True, "observaciones": "",
                    "contribuciones": [Contribucion(agente="validacion", contenido="rúbrica cumplida")]}
        detalle = "; ".join(problemas)
        if state["intentos_validacion"] < settings.max_reintentos_validacion:
            return {"task_completed": False, "observaciones": detalle, "intentos_validacion": 1,
                    "contribuciones": [Contribucion(agente="validacion", ok=False,
                                                    contenido=f"rechazada, vuelve al supervisor: {detalle}")]}
        aviso = f"\n\n(Aviso: la validación automática no pudo confirmar esta respuesta: {detalle}.)"
        return {"task_completed": True, "observaciones": detalle,
                "respuesta_final": state["respuesta_final"] + aviso,
                "contribuciones": [Contribucion(agente="validacion", ok=False,
                                                contenido=f"sin reintentos disponibles, se entrega con aviso: {detalle}")]}

    return validacion


def ruta_validacion(state: EstadoOrquestador) -> Literal["supervisor", "__end__"]:
    return "__end__" if state["task_completed"] else "supervisor"

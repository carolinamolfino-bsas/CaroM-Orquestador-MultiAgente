"""Agente de Análisis/Cómputo: procesa los datos que trajo el investigador.

Herramientas acotadas a PROCESAR (no consultan la base):
- analizar_sentimiento(producto_id): análisis de sentimiento de las reseñas.
- analizar_ventas(producto_id): tendencia, variación, devoluciones y cobertura de stock.
- calcular(expresion): cálculos matemáticos puntuales (evaluador seguro, sin eval()).

Las tres cosas que pide la consigna para este rol: análisis de sentimiento,
cálculos matemáticos y VALIDACIÓN DE ESQUEMAS: antes de calcular, la evidencia
del investigador se valida con modelos Pydantic. Si falta o está mal formada,
la herramienta devuelve un error claro y el analista se lo informa al
supervisor (que puede mandar al investigador a refinar).

Los números los calculan funciones de Python, no el LLM: el modelo decide QUÉ
calcular e interpreta el resultado.
"""

from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, ValidationError

from agents.comun import HerramientaError, a_json, preparar
from datos import normalizar

PROMPT_ANALISTA = """Sos el Agente de Análisis de TecnoSur. Procesás los datos que ya trajo el investigador.
No consultás la base: trabajás con la evidencia compartida que se indica en la instrucción.

Cómo trabajar:
- TODOS los números salen de tus herramientas; nunca calcules de cabeza.
- Para opiniones de clientes usá analizar_sentimiento; para ventas, devoluciones o stock usá analizar_ventas.
  Si la instrucción no aclara, usá las dos para cada producto con evidencia.
- Para otra cuenta puntual (diferencias, porcentajes, comparaciones) usá calcular.
- Si una herramienta dice que falta evidencia, informalo tal cual (qué dato y de qué producto); no inventes.
- Terminá con una conclusión breve (máximo 6 líneas, sin tablas) con las cifras clave (etiqueta de sentimiento, % de reseñas positivas,
  tendencia y variación de ventas, tasa de devolución y si conviene reponer stock)."""


# ----------------------------------------------------------------- esquemas de la evidencia
class Resena(BaseModel):
    fecha: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    estrellas: int = Field(ge=1, le=5)
    texto: str = Field(min_length=1)


class ResenasEvidencia(BaseModel):
    producto_id: str
    producto: str
    resenas: list[Resena] = Field(min_length=1)


class VentaMes(BaseModel):
    mes: str = Field(pattern=r"^\d{4}-\d{2}$")
    unidades: int = Field(ge=0)
    devoluciones: int = Field(ge=0)


class VentasEvidencia(BaseModel):
    producto_id: str
    producto: str
    stock_actual: int = Field(ge=0)
    ventas: list[VentaMes] = Field(min_length=2, description="Al menos 2 meses para ver una tendencia")


def validar_evidencia[M: BaseModel](evidencia: dict[str, Any], clave: str, esquema: type[M],
                                    falta: str) -> M:
    """Lee y valida un dato de la evidencia compartida contra su esquema."""
    if clave not in evidencia:
        raise HerramientaError(falta)
    try:
        return esquema.model_validate(evidencia[clave])
    except ValidationError as e:
        raise HerramientaError(
            f"La evidencia '{clave}' no cumple el esquema esperado ({e.error_count()} errores): "
            "pedile al supervisor que el investigador la vuelva a traer.") from e


# ----------------------------------------------------------------- análisis de sentimiento
# Léxico simple en español (sin tildes). Es un método transparente y reproducible,
# no un modelo entrenado: sirve para reseñas cortas como las de la tienda.
LEXICO: dict[str, int] = {
    "excelente": 2, "recomiendo": 2, "perfecto": 2, "perfecta": 2, "perfectos": 2,
    "bueno": 1, "buena": 1, "buenos": 1, "buen": 1, "bien": 1, "nitida": 1, "rapida": 1,
    "rapido": 1, "conforme": 1, "comodo": 1, "comodos": 1, "claro": 1, "estable": 1,
    "cumple": 1, "economico": 1, "correcto": 0,
    "malo": -2, "mala": -2, "decepcion": -2, "dejodefuncionar": -2, "desconecta": -2,
    "devolvi": -1, "calienta": -1, "falla": -1, "lento": -1, "lenta": -1, "lentos": -1,
    "fragil": -1, "ruido": -1, "ruidoso": -1, "corto": -1, "anda": 1,
}
FRASES = {"dejo de funcionar": "dejodefuncionar"}
NEGACIONES = {"no", "nunca", "ni"}
INTENSIFICADORES = {"muy": 2, "mucho": 2}
ASPECTOS = {
    "imagen": "imagen", "microfono": "micrófono", "enfoque": "enfoque", "clip": "clip", "cable": "cable",
    "puerto": "puertos", "puertos": "puertos", "hdmi": "HDMI", "calienta": "temperatura",
    "desconecta": "conexión", "conexion": "conexión", "lector": "lector de tarjetas",
    "bateria": "batería", "carga": "carga", "sonido": "sonido", "teclas": "teclas", "ruido": "ruido",
    "ruidoso": "ruido", "instalacion": "instalación", "superficie": "superficie", "respuesta": "respuesta",
}


def tokenizar(texto: str) -> list[str]:
    limpio = normalizar(texto)
    for frase, token in FRASES.items():
        limpio = limpio.replace(frase, token)
    return re.findall(r"[a-zñ]+", limpio)


def puntaje_texto(texto: str) -> int:
    """Suma del léxico con negación ('no lo recomiendo') e intensificadores ('muy buena')."""
    tokens = tokenizar(texto)
    total = 0
    for i, token in enumerate(tokens):
        valor = LEXICO.get(token, 0)
        if not valor:
            continue
        previos = tokens[max(0, i - 2):i]
        if any(p in NEGACIONES for p in previos):
            valor = -abs(valor) if valor > 0 else valor
        if i > 0 and tokens[i - 1] in INTENSIFICADORES and valor > 0:
            valor *= INTENSIFICADORES[tokens[i - 1]]
        total += valor
    return total


def analizar_resenas(datos: ResenasEvidencia) -> dict[str, Any]:
    puntajes = [puntaje_texto(r.texto) for r in datos.resenas]
    positivas = sum(p > 0 for p in puntajes)
    negativas = sum(p < 0 for p in puntajes)
    n = len(puntajes)
    indice = round((positivas - negativas) / n, 2)
    etiqueta = "positivo" if indice >= 0.3 else "negativo" if indice <= -0.3 else "mixto"
    criticas: Counter[str] = Counter()
    elogios: Counter[str] = Counter()
    for resena in datos.resenas:
        # Cada aspecto toma la polaridad de SU frase: "la imagen es buena pero el clip es frágil".
        for frase in re.split(r"[.;,:]|\bpero\b|\baunque\b", normalizar(resena.texto)):
            puntaje_frase = puntaje_texto(frase)
            aspectos = {ASPECTOS[t] for t in tokenizar(frase) if t in ASPECTOS}
            if puntaje_frase > 0:
                elogios.update(aspectos)
            elif puntaje_frase < 0:
                criticas.update(aspectos)
    discrepancias = sum(1 for r, p in zip(datos.resenas, puntajes, strict=True)
                        if (r.estrellas >= 4 and p < 0) or (r.estrellas <= 2 and p > 0))
    return {
        "producto_id": datos.producto_id,
        "producto": datos.producto,
        "cantidad_resenas": n,
        "estrellas_promedio": round(sum(r.estrellas for r in datos.resenas) / n, 1),
        "positivas": positivas,
        "neutras": n - positivas - negativas,
        "negativas": negativas,
        "porcentaje_positivas": round(100 * positivas / n),
        "indice_sentimiento": indice,
        "etiqueta": etiqueta,
        "aspectos_elogiados": [a for a, _ in elogios.most_common(3)],
        "aspectos_criticados": [a for a, _ in criticas.most_common(3)],
        "discrepancias_texto_estrellas": discrepancias,
        "metodo": "léxico en español con negaciones e intensificadores; índice = (positivas - negativas) / total",
    }


# ----------------------------------------------------------------- análisis de ventas
def pendiente(valores: list[int]) -> float:
    """Pendiente de la recta de mínimos cuadrados (unidades por mes)."""
    n = len(valores)
    media_x, media_y = (n - 1) / 2, sum(valores) / n
    num = sum((x - media_x) * (y - media_y) for x, y in enumerate(valores))
    den = sum((x - media_x) ** 2 for x in range(n))
    return num / den


def analizar_serie_ventas(datos: VentasEvidencia) -> dict[str, Any]:
    unidades = [v.unidades for v in datos.ventas]
    devoluciones = sum(v.devoluciones for v in datos.ventas)
    total = sum(unidades)
    promedio = total / len(unidades)
    m = pendiente(unidades)
    relativa = m / promedio if promedio else 0.0
    tendencia = "creciente" if relativa > 0.03 else "decreciente" if relativa < -0.03 else "estable"
    ultimos = unidades[-3:]
    demanda_reciente = sum(ultimos) / len(ultimos)
    cobertura = round(datos.stock_actual / demanda_reciente, 1) if demanda_reciente else None
    return {
        "producto_id": datos.producto_id,
        "producto": datos.producto,
        "periodo": f"{datos.ventas[0].mes} a {datos.ventas[-1].mes}",
        "unidades_por_mes": unidades,
        "total_unidades": total,
        "promedio_mensual": round(promedio, 1),
        "variacion_pct": round(100 * (unidades[-1] - unidades[0]) / unidades[0]) if unidades[0] else None,
        "pendiente_unidades_por_mes": round(m, 1),
        "tendencia": tendencia,
        "devoluciones_total": devoluciones,
        "tasa_devolucion_pct": round(100 * devoluciones / total, 1) if total else 0.0,
        "stock_actual": datos.stock_actual,
        "meses_de_cobertura": cobertura,
        "conviene_reponer": cobertura is not None and cobertura < 1.5,
        "criterio_reposicion": "reponer si el stock cubre menos de 1,5 meses de la demanda de los últimos 3 meses",
    }


# ----------------------------------------------------------------- calculadora segura
_OPERADORES: dict[type, Callable[..., float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def evaluar_expresion(expresion: str) -> float:
    """Evalúa + - * / ** % y paréntesis. Rechaza nombres, llamadas y todo lo demás (sin eval())."""

    def _eval(nodo: ast.AST) -> float:
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, int | float) \
                and not isinstance(nodo.value, bool):
            return float(nodo.value)
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPERADORES:
            if isinstance(nodo.op, ast.Pow) and abs(_eval(nodo.right)) > 10:
                raise HerramientaError("Exponente demasiado grande.")
            return _OPERADORES[type(nodo.op)](_eval(nodo.left), _eval(nodo.right))
        if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _OPERADORES:
            return _OPERADORES[type(nodo.op)](_eval(nodo.operand))
        raise HerramientaError("Sólo se admiten números, + - * / ** % y paréntesis.")

    try:
        arbol = ast.parse(expresion.replace(",", "."), mode="eval")
        return _eval(arbol.body)
    except SyntaxError as e:
        raise HerramientaError(f"Expresión inválida: '{expresion}'.") from e
    except ZeroDivisionError as e:
        raise HerramientaError("División por cero.") from e


# ----------------------------------------------------------------- herramientas
class ProductoInput(BaseModel):
    producto_id: str = Field(pattern=r"^[Pp]\d{2}$", description="ID del producto, ej. 'P01'")


class CalcularInput(BaseModel):
    expresion: str = Field(min_length=1, max_length=200, description="Ej. '(41 - 18) / 18 * 100'")


def crear_herramientas_analisis(evidencia: dict[str, Any]) -> list[BaseTool]:
    """Herramientas que leen (sin modificar) una copia de la evidencia compartida."""

    @tool(args_schema=ProductoInput)
    def analizar_sentimiento(producto_id: str) -> str:
        """Analiza el sentimiento de las reseñas de un producto (ya traídas por el investigador)."""
        pid = producto_id.upper()
        datos = validar_evidencia(
            evidencia, f"obtener_resenas:{pid}", ResenasEvidencia,
            f"No hay reseñas de {pid} en la evidencia compartida: el investigador tiene que traerlas "
            "con obtener_resenas.")
        return a_json(analizar_resenas(datos))

    @tool(args_schema=ProductoInput)
    def analizar_ventas(producto_id: str) -> str:
        """Calcula tendencia, variación, tasa de devolución y cobertura de stock de un producto."""
        pid = producto_id.upper()
        datos = validar_evidencia(
            evidencia, f"obtener_ventas:{pid}", VentasEvidencia,
            f"No hay ventas de {pid} en la evidencia compartida: el investigador tiene que traerlas "
            "con obtener_ventas.")
        return a_json(analizar_serie_ventas(datos))

    @tool(args_schema=CalcularInput)
    def calcular(expresion: str) -> str:
        """Calcula una expresión aritmética (números, + - * / ** % y paréntesis)."""
        return a_json({"expresion": expresion, "resultado": round(evaluar_expresion(expresion), 2)})

    return preparar([analizar_sentimiento, analizar_ventas, calcular])


def crear_analista(llm: BaseChatModel, evidencia: dict[str, Any]) -> Any:
    """Agente ReAct de análisis sobre una copia de la evidencia actual."""
    return create_agent(llm, crear_herramientas_analisis(dict(evidencia)), system_prompt=PROMPT_ANALISTA,
                        name="analista")

"""Agente de Búsqueda/Investigación: consulta la base de conocimiento de la tienda.

Herramientas acotadas a TRAER datos (no calcula ni opina):
- buscar_productos(nombre): resuelve un nombre a su producto_id.
- obtener_resenas(producto_id): reseñas de clientes (texto + estrellas).
- obtener_ventas(producto_id, meses): ventas, devoluciones y stock.

La consigna permite "una búsqueda simulada sobre tu Vector DB" o "una función
propia que consulte una base de datos": se eligió la base SQLite de la tienda
para que el repo sea autocontenido y corra sin API keys.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from agents.comun import HerramientaError, a_json, preparar
from datos import TiendaDB

PROMPT_INVESTIGADOR = """Sos el Agente de Investigación de TecnoSur, una tienda de accesorios de computación.
Tu trabajo es TRAER datos con tus herramientas. No calculás ni opinás: eso lo hace el analista.

Cómo trabajar:
- Si te nombran un producto, buscalo SIEMPRE con buscar_productos para obtener su producto_id.
- Después traé lo que pide la instrucción: reseñas (obtener_resenas) y/o ventas (obtener_ventas).
  Si la instrucción no aclara, traé las dos cosas.
- Si buscar_productos devuelve VARIOS productos, no elijas uno: traé los datos de TODOS
  (no sólo del primero) e informá cada uno con su nombre y producto_id.
- Si un producto no existe, decilo; no inventes datos.
- Terminá con un resumen breve, de 2 a 4 líneas: qué datos trajiste (producto, producto_id, cantidad de
  reseñas, meses de ventas). No copies las reseñas ni armes tablas: los datos ya quedan guardados como evidencia."""


class BuscarProductosInput(BaseModel):
    nombre: str = Field(min_length=2, description="Nombre o parte del nombre del producto, ej. 'webcam'")


class ProductoInput(BaseModel):
    producto_id: str = Field(pattern=r"^[Pp]\d{2}$", description="ID del producto, ej. 'P01'")


class VentasInput(ProductoInput):
    meses: int = Field(default=6, ge=1, le=6, description="Cantidad de meses hacia atrás (máximo 6)")


def crear_herramientas_investigacion(db: TiendaDB) -> list[BaseTool]:
    @tool(args_schema=BuscarProductosInput)
    async def buscar_productos(nombre: str) -> str:
        """Busca productos de la tienda por nombre (sin importar tildes ni mayúsculas) y devuelve su producto_id."""
        encontrados = await db.buscar_productos(nombre)
        if not encontrados:
            palabras = nombre.split()
            pista = (f"Reintentá con una sola palabra (por ejemplo '{palabras[0]}')."
                     if len(palabras) > 1 else "Ese producto no está en el catálogo de TecnoSur.")
            raise HerramientaError(f"No hay productos que coincidan con '{nombre}'. {pista}")
        datos: dict[str, Any] = {"consulta": nombre, "cantidad": len(encontrados), "productos": encontrados}
        if len(encontrados) > 1:
            datos["nota"] = "Hay varios productos: traé los datos de todos, no sólo del primero."
        return a_json(datos)

    async def _producto(producto_id: str) -> dict[str, Any]:
        producto = await db.producto(producto_id)
        if producto is None:
            raise HerramientaError(
                f"No existe el producto {producto_id}. Usá buscar_productos para obtener el producto_id.")
        return producto

    @tool(args_schema=ProductoInput)
    async def obtener_resenas(producto_id: str) -> str:
        """Devuelve las reseñas de clientes de un producto: fecha, estrellas (1 a 5) y texto."""
        producto = await _producto(producto_id)
        resenas = await db.resenas(producto["producto_id"])
        return a_json({"producto_id": producto["producto_id"], "producto": producto["nombre"],
                       "cantidad": len(resenas), "resenas": resenas})

    @tool(args_schema=VentasInput)
    async def obtener_ventas(producto_id: str, meses: int = 6) -> str:
        """Devuelve las ventas y devoluciones mensuales de un producto y su stock actual."""
        producto = await _producto(producto_id)
        ventas = await db.ventas(producto["producto_id"], meses)
        return a_json({"producto_id": producto["producto_id"], "producto": producto["nombre"],
                       "precio": producto["precio"], "stock_actual": producto["stock"], "ventas": ventas})

    return preparar([buscar_productos, obtener_resenas, obtener_ventas])


def crear_investigador(llm: BaseChatModel, db: TiendaDB) -> Any:
    """Agente ReAct de investigación (create_agent = sucesor de create_react_agent)."""
    return create_agent(llm, crear_herramientas_investigacion(db), system_prompt=PROMPT_INVESTIGADOR,
                        name="investigador")

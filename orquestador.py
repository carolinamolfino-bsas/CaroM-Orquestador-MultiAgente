"""Punto de entrada del sistema: arma el grafo y responde preguntas.

    orquestador = await Orquestador.crear(Settings.from_env())
    resultado = await orquestador.consultar("¿Qué opinan de la Webcam HD y cómo vienen sus ventas?")
    print(a_log(resultado))
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig

from config import Settings, build_llm
from datos import TiendaDB
from errores import ERRORES_DE_SERVICIO, ServicioError
from graph import Modelos, build_graph
from state import estado_inicial
from traza import Resultado, construir_resultado


class Orquestador:
    def __init__(self, settings: Settings, modelos: Modelos, db: TiendaDB):
        self.settings = settings
        self.db = db
        self.grafo = build_graph(modelos, db, settings)

    @classmethod
    async def crear(cls, settings: Settings, modelos: Modelos | None = None) -> Orquestador:
        """Crea la base de la tienda si hace falta y arma el grafo."""
        db = TiendaDB(settings.db_path)
        await db.inicializar()
        return cls(settings, modelos or Modelos.uno_para_todos(build_llm(settings)), db)

    async def consultar(self, pregunta: str,
                        al_avanzar: Callable[[str, dict[str, Any]], None] | None = None) -> Resultado:
        """Corre el grafo completo para una pregunta y devuelve la traza de delegación.

        `al_avanzar(nodo, cambios)` se llama cada vez que termina un nodo (para mostrar progreso).
        """
        inicio = time.perf_counter()
        config: RunnableConfig = {"recursion_limit": self.settings.recursion_limit_grafo}
        estado: dict[str, Any] = {}
        try:
            async for modo, datos in self.grafo.astream(estado_inicial(pregunta), config=config,
                                                         stream_mode=["updates", "values"]):
                fragmento: dict[str, Any] = datos if isinstance(datos, dict) else {}
                if modo == "values":
                    estado = fragmento
                elif al_avanzar:
                    for nodo, cambios in fragmento.items():
                        al_avanzar(nodo, cambios or {})
        except ERRORES_DE_SERVICIO as e:
            # Sólo errores del proveedor o la red; un bug se propaga con su traceback.
            raise ServicioError(e) from e
        return construir_resultado(estado, segundos=time.perf_counter() - inicio,
                                   modelo=f"{self.settings.proveedor}/{self.settings.modelo}")

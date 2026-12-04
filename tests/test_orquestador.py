"""Tests offline: grafo real, base SQLite real y herramientas reales; sólo el LLM es un guion."""

from __future__ import annotations

import asyncio
import json
import typing
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException
from langgraph.graph import MessagesState

from agents.analyst_agent import (
    ResenasEvidencia,
    crear_herramientas_analisis,
    evaluar_expresion,
    puntaje_texto,
)
from agents.comun import HerramientaError
from agents.research_agent import crear_herramientas_investigacion
from config import Settings
from datos import TiendaDB
from errores import ServicioError
from graph import Modelos, mermaid
from orquestador import Orquestador
from state import Contribucion, EstadoOrquestador, fusionar_evidencia
from supervisor import ruta_supervisor
from tests.fakes import FakeSupervisor, FakeToolModel, llamar, responder
from traza import a_log
from validacion import cifras_no_verificables, evaluar_rubrica, leer_numero, ruta_validacion

RAIZ = Path(__file__).resolve().parent.parent
PREGUNTA = "¿Qué opinan de la Webcam HD y cómo vienen sus ventas?"
RESPUESTA_OK = ("La Webcam HD tiene opiniones positivas (75 % de reseñas positivas) y ventas crecientes "
                "(+128 %). Conviene reponer: el stock cubre 0,9 meses.")


def decision(siguiente: str, instruccion: str = "", motivo: str = "") -> dict:
    return {"siguiente": siguiente, "instruccion": instruccion, "motivo": motivo}


def investigador_webcam() -> FakeToolModel:
    return FakeToolModel(guion=[
        llamar("buscar_productos", nombre="webcam"),
        llamar("obtener_resenas", producto_id="P01"),
        llamar("obtener_ventas", producto_id="P01"),
        responder("Traje 8 reseñas y 6 meses de ventas de la Webcam HD (P01)."),
    ])


def analista_webcam() -> FakeToolModel:
    return FakeToolModel(guion=[
        llamar("analizar_sentimiento", producto_id="P01"),
        llamar("analizar_ventas", producto_id="P01"),
        responder("Sentimiento positivo y ventas en alza."),
    ])


def flujo_completo() -> list[dict]:
    return [decision("investigador", "Traé reseñas y ventas de la Webcam HD", "faltan datos"),
            decision("analista", "Analizá reseñas y ventas de P01", "hay datos sin analizar"),
            decision("FINALIZAR", motivo="rúbrica cumplida")]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(modelo="fake", db_path=tmp_path / "tienda.db")


def consultar(settings: Settings, modelos: Modelos, pregunta: str = PREGUNTA):
    async def _run():
        orquestador = await Orquestador.crear(settings, modelos)
        return await orquestador.consultar(pregunta)

    return asyncio.run(_run())


def db_lista(settings: Settings) -> TiendaDB:
    db = TiendaDB(settings.db_path)
    asyncio.run(db.inicializar())
    return db


# ------------------------------------------------------------------ estado
def test_estado_hereda_de_messages_state_y_tiene_reducers():
    assert MessagesState in EstadoOrquestador.__orig_bases__  # type: ignore[attr-defined]
    hints = typing.get_type_hints(EstadoOrquestador, include_extras=True)
    for campo in ("messages", "next_agent", "task_completed", "contribuciones", "evidencia", "pasos"):
        assert campo in hints
    assert hints["contribuciones"].__metadata__  # reducer operator.add
    assert fusionar_evidencia({"a": 1, "b": 1}, {"b": 2, "c": 3}) == {"a": 1, "b": 2, "c": 3}


def test_las_aristas_condicionales_devuelven_literal():
    destinos = typing.get_args(typing.get_type_hints(ruta_supervisor)["return"])
    assert set(destinos) == {"investigador", "analista", "sintesis"}
    assert set(typing.get_args(typing.get_type_hints(ruta_validacion)["return"])) == {"supervisor", "__end__"}


def test_mermaid_tiene_supervisor_especialistas_y_validacion():
    diagrama = mermaid()
    for nodo in ("supervisor", "investigador", "analista", "sintesis", "validacion", "__end__"):
        assert nodo in diagrama
    assert "supervisor -.-> investigador" in diagrama and "validacion -.-> supervisor" in diagrama


# ------------------------------------------------------------------ flujo completo
def test_delegacion_investigador_analista_y_cierre(settings: Settings):
    analista = analista_webcam()
    modelos = Modelos(FakeSupervisor(decisiones=flujo_completo()), investigador_webcam(), analista,
                      FakeToolModel(guion=[responder(RESPUESTA_OK)]))
    r = consultar(settings, modelos)
    assert [c.agente for c in r.contribuciones] == [
        "supervisor", "investigador", "supervisor", "analista", "supervisor", "sintesis", "validacion"]
    assert r.validacion_ok and r.respuesta == RESPUESTA_OK
    assert {"obtener_resenas:P01", "obtener_ventas:P01", "analizar_sentimiento:P01",
            "analizar_ventas:P01"} <= r.evidencia.keys()
    investigador = r.contribuciones[1]
    assert investigador.herramientas[0] == 'buscar_productos(nombre="webcam")'
    assert "obtener_ventas:P01" in investigador.evidencia
    assert r.evidencia["analizar_ventas:P01"]["conviene_reponer"] is True
    texto = a_log(r)
    assert "Supervisor → investigador" in texto and "Validación: ✔" in texto


def test_especialista_recibe_solo_su_instruccion_no_todo_el_historial(settings: Settings):
    analista = analista_webcam()
    modelos = Modelos(FakeSupervisor(decisiones=flujo_completo()), investigador_webcam(), analista,
                      FakeToolModel(guion=[responder(RESPUESTA_OK)]))
    consultar(settings, modelos)
    primeros = analista.registro["mensajes"][0]
    assert len(primeros) == 2  # system prompt + instrucción
    instruccion = str(primeros[1].content)
    assert instruccion.startswith("Analizá reseñas y ventas de P01")
    assert "obtener_resenas:P01" in instruccion  # contexto necesario: qué evidencia hay
    assert PREGUNTA not in instruccion and "Traje 8 reseñas" not in instruccion


def test_fuera_de_tema_cierra_sin_especialistas(settings: Settings):
    sintesis = FakeToolModel(guion=[responder("Sólo puedo ayudarte con productos de TecnoSur.")])
    modelos = Modelos(FakeSupervisor(decisiones=[decision("FINALIZAR", motivo="no es sobre la tienda")]),
                      FakeToolModel(guion=[responder("no debería usarse")]),
                      FakeToolModel(guion=[responder("no debería usarse")]), sintesis)
    r = consultar(settings, modelos, "¿Quién ganó el Mundial 2022?")
    assert r.especialistas == [] and r.validacion_ok and r.pasos_supervisor == 1


# ------------------------------------------------------------------ supervisor infinito
def test_limite_de_pasos_corta_un_supervisor_que_nunca_termina(settings: Settings):
    settings = settings.model_copy(update={"max_pasos": 3, "max_actuaciones_por_agente": 10})
    siempre = FakeSupervisor(decisiones=[decision("investigador", "Buscá la webcam")])
    investigador = FakeToolModel(guion=[responder("No traje nada.")])
    modelos = Modelos(siempre, investigador, FakeToolModel(guion=[responder("-")]),
                      FakeToolModel(guion=[responder("No pude completar el análisis.")]))
    r = consultar(settings, modelos)
    assert r.pasos_supervisor == 4  # 3 decisiones del modelo + el corte por límite
    assert r.especialistas == ["investigador"] * 3
    assert "límite de 3 pasos" in r.contribuciones[-3].contenido


def test_limite_por_especialista(settings: Settings):
    settings = settings.model_copy(update={"max_actuaciones_por_agente": 2})
    siempre = FakeSupervisor(decisiones=[decision("investigador", "Buscá la webcam")])
    modelos = Modelos(siempre, FakeToolModel(guion=[responder("Nada.")]), FakeToolModel(guion=[responder("-")]),
                      FakeToolModel(guion=[responder("Sin datos.")]))
    r = consultar(settings, modelos)
    assert r.especialistas == ["investigador", "investigador"]
    assert "ya intervino 2 veces" in r.contribuciones[-3].contenido


def test_salida_no_estructurada_usa_regla_de_respaldo(settings: Settings):
    roto = FakeSupervisor(decisiones=[OutputParserException("no es JSON")])
    modelos = Modelos(roto, investigador_webcam(), analista_webcam(),
                      FakeToolModel(guion=[responder(RESPUESTA_OK)]))
    r = consultar(settings, modelos)
    assert r.especialistas == ["investigador", "analista"]
    assert all("regla de respaldo" in c.contenido for c in r.contribuciones if c.agente == "supervisor")
    assert r.validacion_ok


# ------------------------------------------------------------------ validación y refinamiento
def test_validacion_rechaza_cifra_inventada_y_el_supervisor_refina(settings: Settings):
    sup = FakeSupervisor(decisiones=[*flujo_completo(), decision("FINALIZAR", motivo="corregir cifras")])
    sintesis = FakeToolModel(guion=[responder("Las ventas crecieron 300 % y tiene 4,9 estrellas."),
                                    responder(RESPUESTA_OK)])
    r = consultar(settings, Modelos(sup, investigador_webcam(), analista_webcam(), sintesis))
    agentes = [c.agente for c in r.contribuciones]
    assert agentes[-5:] == ["sintesis", "validacion", "supervisor", "sintesis", "validacion"]
    rechazo = r.contribuciones[-4]
    assert not rechazo.ok and "300" in rechazo.contenido and "4,9" in rechazo.contenido
    assert "corregir" in str(sup.registro["mensajes"][-1][1].content).lower()  # el supervisor ve la observación
    assert r.validacion_ok and r.rechazos_validacion == 1 and r.respuesta == RESPUESTA_OK


def test_sin_reintentos_entrega_con_aviso_visible(settings: Settings):
    sup = FakeSupervisor(decisiones=[*flujo_completo(), decision("FINALIZAR")])
    sintesis = FakeToolModel(guion=[responder("Vendió 999 unidades.")])
    r = consultar(settings, Modelos(sup, investigador_webcam(), analista_webcam(), sintesis))
    assert not r.validacion_ok and r.rechazos_validacion == 1
    assert "Aviso: la validación automática no pudo confirmar" in r.respuesta


def test_validacion_exige_analizar_los_datos_traidos():
    evidencia = {"obtener_ventas:P02": {"producto_id": "P02", "producto": "Hub USB-C 7 en 1"}}
    problemas = evaluar_rubrica("El hub vende poco.", evidencia, "¿cómo vende el hub?")
    assert problemas == ["falta el análisis de ventas de Hub USB-C 7 en 1 (P02)"]


def test_lectura_de_numeros_y_cifras_verificables():
    assert leer_numero("14.500") == 14500 and leer_numero("4,2") == 4.2 and leer_numero("4.5") == 4.5
    evidencia = {"x": {"precio": 6200, "tasa": 3.6, "variacion": 127.8, "fecha": "2026-11-14"}}
    assert cifras_no_verificables("Cuesta $6.200, devolución 3,6 %, +128 % en 2026, 6 meses.",
                                  evidencia, "") == []
    assert cifras_no_verificables("Subió 45 %.", evidencia, "") == ["45"]
    assert cifras_no_verificables("En 2022...", {}, "¿Quién ganó el Mundial de 2022?") == []


# ------------------------------------------------------------------ herramientas y conflictos
def test_analista_sin_evidencia_informa_que_faltan_datos(settings: Settings):
    sup = FakeSupervisor(decisiones=[decision("analista", "Analizá la Webcam HD (P01)"),
                                     decision("investigador", "Traé reseñas y ventas de la Webcam HD"),
                                     decision("analista", "Analizá P01"), decision("FINALIZAR")])
    analista = FakeToolModel(guion=[
        llamar("analizar_sentimiento", producto_id="P01"),
        responder("Falta evidencia: el investigador tiene que traer las reseñas de P01."),
        llamar("analizar_sentimiento", producto_id="P01"), llamar("analizar_ventas", producto_id="P01"),
        responder("Listo."),
    ])
    r = consultar(settings, Modelos(sup, investigador_webcam(), analista,
                                    FakeToolModel(guion=[responder(RESPUESTA_OK)])))
    primer_analisis = next(c for c in r.contribuciones if c.agente == "analista")
    assert not primer_analisis.ok and "No hay reseñas de P01" in primer_analisis.contenido
    assert r.especialistas == ["analista", "investigador", "analista"] and r.validacion_ok


def test_herramientas_de_investigacion(settings: Settings):
    tools = {t.name: t for t in crear_herramientas_investigacion(db_lista(settings))}
    ambiguo = json.loads(asyncio.run(tools["buscar_productos"].ainvoke({"nombre": "auriculares"})))
    assert ambiguo["cantidad"] == 2
    assert "ERROR: No hay productos" in asyncio.run(tools["buscar_productos"].ainvoke({"nombre": "impresora"}))
    assert "ERROR: argumentos inválidos" in asyncio.run(tools["obtener_resenas"].ainvoke({"producto_id": "webcam"}))
    assert "ERROR: No existe el producto P99" in asyncio.run(tools["obtener_ventas"].ainvoke({"producto_id": "P99"}))
    ventas = json.loads(asyncio.run(tools["obtener_ventas"].ainvoke({"producto_id": "p01", "meses": 3})))
    assert [v["mes"] for v in ventas["ventas"]] == ["2026-09", "2026-10", "2026-11"]


def test_validacion_de_esquema_de_la_evidencia():
    malas = {"obtener_resenas:P01": {"producto_id": "P01", "producto": "Webcam HD",
                                     "resenas": [{"fecha": "ayer", "estrellas": 9, "texto": "x"}]}}
    tool = {t.name: t for t in crear_herramientas_analisis(malas)}["analizar_sentimiento"]
    assert "no cumple el esquema" in tool.invoke({"producto_id": "P01"})
    assert ResenasEvidencia.model_fields["resenas"].metadata  # min_length=1


def test_sentimiento_con_negacion_e_intensificador():
    assert puntaje_texto("No lo recomiendo") < 0
    assert puntaje_texto("Muy buena") == 2 and puntaje_texto("buena") == 1
    assert puntaje_texto("Dejó de funcionar") < 0


def test_calculadora_segura():
    assert evaluar_expresion("(41 - 18) / 18 * 100") == pytest.approx(127.78, abs=0.01)
    assert evaluar_expresion("4,5 * 2") == 9
    for peligrosa in ("__import__('os').system('dir')", "open('x')", "2 ** 1000", "1 / 0"):
        with pytest.raises(HerramientaError):
            evaluar_expresion(peligrosa)


# ------------------------------------------------------------------ excepciones acotadas (Entrega 1)
def test_un_bug_en_una_herramienta_no_se_oculta(settings: Settings, monkeypatch: pytest.MonkeyPatch):
    async def con_bug(self, producto_id: str):
        raise KeyError("bug de programación")

    monkeypatch.setattr(TiendaDB, "resenas", con_bug)
    modelos = Modelos(FakeSupervisor(decisiones=flujo_completo()), investigador_webcam(), analista_webcam(),
                      FakeToolModel(guion=[responder("-")]))
    with pytest.raises(KeyError, match="bug de programación"):
        consultar(settings, modelos)


def test_error_del_proveedor_se_traduce_a_servicio_error(settings: Settings):
    caido = FakeSupervisor(decisiones=[ConnectionError("Ollama no responde")])
    modelos = Modelos(caido, investigador_webcam(), analista_webcam(), FakeToolModel(guion=[responder("-")]))
    with pytest.raises(ServicioError, match="Ollama no responde"):
        consultar(settings, modelos)


# ------------------------------------------------------------------ repo (devoluciones de los profes)
def test_requirements_unico_incluye_herramientas_de_test():
    req = (RAIZ / "requirements.txt").read_text(encoding="utf-8")
    for paquete in ("pytest", "ruff", "mypy", "langgraph", "langchain"):
        assert f"\n{paquete}" in req
    assert "git+" not in req and not (RAIZ / "requirements-dev.txt").exists()


def test_estructura_pedida_por_la_consigna():
    for ruta in ("state.py", "agents/research_agent.py", "agents/analyst_agent.py", "graph.py", "README.md",
                 "demo_delegacion.ipynb"):
        assert (RAIZ / ruta).exists(), ruta


def test_contribucion_registra_autor_y_evidencia():
    c = Contribucion(agente="investigador", contenido="x", evidencia=["obtener_resenas:P01"])
    assert c.ok and c.model_dump()["agente"] == "investigador"


# ------------------------------------------------------------------ proveedores (Ollama local y Groq remoto)
def test_groq_usa_la_api_compatible_con_openai(monkeypatch: pytest.MonkeyPatch):
    from config import GROQ_URL, MissingAPIKeyError, Proveedor, build_llm

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_falsa")
    s = Settings.from_env(proveedor="groq")
    assert s.proveedor is Proveedor.GROQ
    assert s.modelo == "openai/gpt-oss-120b"  # no hereda el LLM_MODEL de Ollama del .env
    llm = build_llm(s)
    assert type(llm).__name__ == "ChatOpenAI" and llm.openai_api_base == GROQ_URL  # type: ignore[attr-defined]
    assert "gsk_falsa" not in repr(s)  # la key es SecretStr
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY"):
        build_llm(Settings.from_env(proveedor="groq"))


def test_el_env_elige_proveedor_y_modelo(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert Settings.from_env().modelo == "qwen2.5:7b"
    assert Settings.from_env(proveedor="groq", modelo="llama-3.3-70b-versatile").modelo == "llama-3.3-70b-versatile"


def test_decision_del_supervisor_cumple_el_modo_estricto():
    from langchain_core.utils.function_calling import convert_to_openai_function

    from supervisor import DecisionSupervisor

    esquema = convert_to_openai_function(DecisionSupervisor, strict=True)["parameters"]
    assert set(esquema["required"]) == {"siguiente", "instruccion", "motivo"}


# ------------------------------------------------------------------ techo del especialista (corrida real con Groq)
def test_especialista_cortado_por_el_techo_conserva_la_evidencia(settings: Settings):
    settings = settings.model_copy(update={"max_herramientas_especialista": 2, "max_actuaciones_por_agente": 1})
    assert settings.recursion_limit_especialista == 7
    incansable = FakeToolModel(guion=[llamar("buscar_productos", nombre="webcam"),
                                      llamar("obtener_resenas", producto_id="P01"),
                                      llamar("obtener_ventas", producto_id="P01"),
                                      llamar("buscar_productos", nombre="hub"),
                                      llamar("obtener_resenas", producto_id="P02")])
    sup = FakeSupervisor(decisiones=[decision("investigador", "Traé reseñas y ventas de la Webcam HD y del Hub"),
                                     decision("FINALIZAR")])
    r = consultar(settings, Modelos(sup, incansable, analista_webcam(),
                                    FakeToolModel(guion=[responder("Datos parciales.")])))
    investigador = next(c for c in r.contribuciones if c.agente == "investigador")
    assert not investigador.ok and investigador.contenido.startswith("Se cortó al llegar a su límite")
    assert {"obtener_resenas:P01", "obtener_ventas:P01"} <= r.evidencia.keys()  # no se pierde lo conseguido


def test_techo_por_defecto_alcanza_para_dos_productos():
    # 2 productos x (buscar + reseñas + ventas) = 6 herramientas: entran holgadas en el techo por defecto.
    assert Settings(modelo="x").recursion_limit_especialista >= 2 * 6 + 1


def test_chequeo_de_producto_inexistente_reconoce_variantes():
    from main import niega_catalogo

    assert niega_catalogo("En el catálogo de TecnoSur no se encontró ningún producto que coincida")
    assert niega_catalogo("No tenemos impresoras.") and niega_catalogo("Ese producto no está en el catálogo")
    assert not niega_catalogo("La impresora 3D tiene 4,5 estrellas.")


def test_busqueda_ambigua_pide_traer_todos(settings: Settings):
    tools = {t.name: t for t in crear_herramientas_investigacion(db_lista(settings))}
    datos = json.loads(asyncio.run(tools["buscar_productos"].ainvoke({"nombre": "auriculares"})))
    assert "todos" in datos["nota"]


# ------------------------------------------------------------------ corrida en tandas (PC que se tilda con Ollama)
def test_tandas_de_a_un_escenario_se_unen_en_una_traza(settings: Settings, tmp_path: Path):
    from main import unir_tandas

    modelos = Modelos(FakeSupervisor(decisiones=flujo_completo()), investigador_webcam(), analista_webcam(),
                      FakeToolModel(guion=[responder(RESPUESTA_OK)]))
    r = consultar(settings, modelos)
    base = tmp_path / "ejemplos" / "traza_ollama"
    base.parent.mkdir()
    for n, marcas in ((2, ["✘ dos"]), (1, ["✔ uno", "✔ otro"])):  # el orden de guardado no importa
        entrada = {"escenario": f"Escenario {n}", "descripcion": "d", "chequeos": marcas, **r.model_dump()}
        (base.parent / f"traza_ollama_esc{n}.json").write_text(json.dumps([entrada]), encoding="utf-8")
    assert unir_tandas(base) == 0
    log = base.with_suffix(".log").read_text(encoding="utf-8")
    assert log.index("## Escenario 1") < log.index("## Escenario 2")
    assert "Supervisor → investigador" in log and log.rstrip().endswith("Resumen: 2/3 chequeos con el comportamiento esperado.")
    assert len(json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))) == 2


def test_unir_sin_tandas_avisa(tmp_path: Path):
    from main import unir_tandas

    assert unir_tandas(tmp_path / "nada") == 1


def test_escenario_fuera_de_rango_se_rechaza():
    from main import main

    with pytest.raises(SystemExit):
        main(["--escenario", "7"])


# ------------------------------------------------------------------ modelo local que entra en bucle (corrida real con Ollama)
def test_bucle_de_repeticion_de_ollama_usa_la_regla_de_respaldo(settings: Settings):
    from ollama import ResponseError

    en_bucle = FakeSupervisor(decisiones=[ResponseError("prediction aborted, token repeat limit reached", -1)])
    modelos = Modelos(en_bucle, investigador_webcam(), analista_webcam(), FakeToolModel(guion=[responder(RESPUESTA_OK)]))
    r = consultar(settings, modelos)
    assert r.especialistas == ["investigador", "analista"] and r.validacion_ok


def test_otro_error_de_ollama_no_se_oculta(settings: Settings):
    from ollama import ResponseError

    caido = FakeSupervisor(decisiones=[ResponseError("model 'qwen2.5:7b' not found", 404)])
    modelos = Modelos(caido, investigador_webcam(), analista_webcam(), FakeToolModel(guion=[responder("-")]))
    with pytest.raises(ServicioError, match="not found"):
        consultar(settings, modelos)


def test_con_ollama_el_supervisor_usa_tool_calling_y_respuestas_acotadas():
    from config import build_llm
    from supervisor import decisor_estructurado

    llm = build_llm(Settings(modelo="qwen2.5:7b"))
    assert llm.num_predict == 1024  # type: ignore[attr-defined]
    decisor = decisor_estructurado(llm)
    assert "tools" in decisor.first.kwargs  # type: ignore[attr-defined]


def test_especialista_en_bucle_entrega_lo_que_consiguio(settings: Settings):
    from ollama import ResponseError

    bucle = ResponseError("prediction aborted, token repeat limit reached", -1)
    investigador = FakeToolModel(guion=[llamar("buscar_productos", nombre="webcam"),
                                        llamar("obtener_resenas", producto_id="P01"), bucle])
    sup = FakeSupervisor(decisiones=[decision("investigador", "Traé reseñas de la Webcam HD"), decision("FINALIZAR")])
    r = consultar(settings, Modelos(sup, investigador, analista_webcam(),
                                    FakeToolModel(guion=[responder("Sin análisis.")])))
    aporte = next(c for c in r.contribuciones if c.agente == "investigador")
    assert not aporte.ok and "bucle de repetición" in aporte.contenido
    assert "obtener_resenas:P01" in r.evidencia


def test_sintesis_en_bucle_reintenta_corto_y_si_no_avisa(settings: Settings):
    from ollama import ResponseError

    bucle = ResponseError("prediction aborted, token repeat limit reached", -1)
    fuera = [decision("FINALIZAR", motivo="no es sobre la tienda")]
    r1 = consultar(settings, Modelos(FakeSupervisor(decisiones=fuera), investigador_webcam(), analista_webcam(),
                                     FakeToolModel(guion=[bucle, responder("Sólo ayudo con TecnoSur.")])), "¿Mundial?")
    assert r1.respuesta == "Sólo ayudo con TecnoSur."
    r2 = consultar(settings, Modelos(FakeSupervisor(decisiones=fuera), investigador_webcam(), analista_webcam(),
                                     FakeToolModel(guion=[bucle, bucle])), "¿Mundial?")
    assert r2.respuesta.startswith("No pude redactar la respuesta")


def test_progreso_visible_mientras_trabaja(settings: Settings, capsys: pytest.CaptureFixture[str]):
    from main import mostrar_avance

    vistos: list[str] = []

    async def _run():
        o = await Orquestador.crear(settings, Modelos(FakeSupervisor(decisiones=flujo_completo()),
                                                      investigador_webcam(), analista_webcam(),
                                                      FakeToolModel(guion=[responder(RESPUESTA_OK)])))
        return await o.consultar(PREGUNTA, al_avanzar=lambda n, c: (vistos.append(n), mostrar_avance(n, c)))

    r = asyncio.run(_run())
    assert vistos == ["supervisor", "investigador", "supervisor", "analista", "supervisor", "sintesis", "validacion"]
    assert r.validacion_ok and "… investigador: 3 herramienta(s)" in capsys.readouterr().out

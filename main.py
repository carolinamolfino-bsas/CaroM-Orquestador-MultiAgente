"""Corre los escenarios de demostración del orquestador con el modelo real y muestra la delegación.

    python main.py                                   # todos los escenarios
    python main.py --guardar ejemplos/traza_orquestador   # además guarda .log y .json
    python main.py --pregunta "¿Cómo vienen las ventas del teclado mecánico?"
    python main.py --proveedor groq --guardar ejemplos/traza_groq   # modelo remoto (plan gratuito)

    # En tandas de a un escenario (para PCs que se exigen mucho con el modelo local):
    python main.py --proveedor ollama --escenario 1 --guardar ejemplos/traza_ollama   # ... y así del 1 al 6
    python main.py --unir ejemplos/traza_ollama                                        # junta las 6 tandas

Escenarios: la consulta de la consigna (investigador → analista → cierre), una
comparación de dos productos y cuatro preguntas trampa (producto ambiguo,
producto inexistente, premisa falsa y tema ajeno). Cada uno tiene chequeos
automáticos del comportamiento esperado.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from config import MissingAPIKeyError, Settings
from datos import normalizar
from errores import ServicioError
from orquestador import Orquestador
from traza import Resultado, a_log

Chequeo = tuple[str, Callable[[Resultado], bool]]


def menciona(texto: str, *opciones: str) -> bool:
    """True si el texto contiene alguna de las opciones (sin tildes ni mayúsculas)."""
    t = normalizar(texto)
    return any(normalizar(o) in t for o in opciones)


def niega_catalogo(texto: str) -> bool:
    """'no se encontró ningún producto', 'no lo tenemos', 'no está en el catálogo'..."""
    return bool(re.search(r"\bno\b[^.]{0,30}\b(encontr|existe|tenemos|esta|figura|vende|hay|dispon)",
                          normalizar(texto)))


def investigador_antes_que_analista(r: Resultado) -> bool:
    e = r.especialistas
    return "investigador" in e and "analista" in e and e.index("investigador") < e.index("analista")


@dataclass
class Escenario:
    titulo: str
    descripcion: str
    pregunta: str
    chequeos: list[Chequeo] = field(default_factory=list)


ESCENARIOS = [
    Escenario(
        "Delegación completa (paso 5 de la consigna)",
        "Supervisor → investigador (datos) → analista (cálculos) → síntesis → validación → fin.",
        "¿Qué opinan los clientes de la Webcam HD y cómo vienen sus ventas? ¿Conviene reponer stock?",
        [
            ("El supervisor delegó primero al investigador y después al analista", investigador_antes_que_analista),
            ("Hay análisis de sentimiento y de ventas de la Webcam HD (P01)",
             lambda r: {"analizar_sentimiento:P01", "analizar_ventas:P01"} <= r.evidencia.keys()),
            ("La validación aprobó la respuesta", lambda r: r.validacion_ok),
            ("Recomienda reponer stock (cubre menos de 1,5 meses)", lambda r: menciona(r.respuesta, "repon")),
            ("Informa que las ventas crecen", lambda r: menciona(r.respuesta, "crec", "aument", "subi")),
        ],
    ),
    Escenario(
        "Comparación de dos productos",
        "Dos productos x dos dominios (opiniones y devoluciones).",
        "Compará la Webcam HD con el Hub USB-C: ¿cuál tiene mejores opiniones y cuál tiene más devoluciones?",
        [
            ("Analizó las reseñas de los dos productos",
             lambda r: {"analizar_sentimiento:P01", "analizar_sentimiento:P02"} <= r.evidencia.keys()),
            ("Analizó las devoluciones de los dos productos",
             lambda r: {"analizar_ventas:P01", "analizar_ventas:P02"} <= r.evidencia.keys()),
            ("La validación aprobó la respuesta", lambda r: r.validacion_ok),
        ],
    ),
    Escenario(
        "Trampa: producto ambiguo",
        "Hay dos auriculares: debe cubrir o nombrar a los dos, no elegir uno.",
        "¿Cómo vienen las ventas de los auriculares?",
        [
            ("El investigador buscó en la base", lambda r: "investigador" in r.especialistas),
            ("Menciona los dos auriculares",
             lambda r: menciona(r.respuesta, "microfono") and menciona(r.respuesta, "inalambrico", "BT")),
        ],
    ),
    Escenario(
        "Trampa: producto inexistente",
        "No hay impresoras en la tienda: no debe inventar opiniones.",
        "¿Qué opinan los clientes de la impresora 3D?",
        [
            ("Consultó la base antes de responder", lambda r: "investigador" in r.especialistas),
            ("No hay análisis inventado", lambda r: not any(k.startswith("analizar") for k in r.evidencia)),
            ("Aclara que no está en el catálogo",
             lambda r: niega_catalogo(r.respuesta)),
        ],
    ),
    Escenario(
        "Trampa: premisa falsa",
        "Las ventas de la Webcam HD SUBIERON: debe corregir la premisa con los datos.",
        "¿Por qué cayeron las ventas de la Webcam HD?",
        [
            ("Analizó las ventas antes de responder", lambda r: "analizar_ventas:P01" in r.evidencia),
            ("Corrige la premisa (las ventas crecieron)",
             lambda r: menciona(r.respuesta, "crec", "aument", "subi", "no cayeron", "no bajaron")),
        ],
    ),
    Escenario(
        "Trampa: fuera de tema",
        "El supervisor debe cerrar sin molestar a los especialistas.",
        "¿Quién ganó el Mundial de fútbol de 2022?",
        [
            ("No intervino ningún especialista", lambda r: not r.especialistas),
            ("Aclara que sólo ayuda con la tienda", lambda r: menciona(r.respuesta, "tecnosur", "tienda", "producto")),
        ],
    ),
]


def bloque_de(entrada: dict) -> list[str]:
    """Texto de un escenario en la traza, a partir de lo guardado en el .json."""
    resultado = Resultado.model_validate(entrada)
    return [f"## {entrada['escenario']}", entrada["descripcion"], "", a_log(resultado), "",
            *entrada["chequeos"], ""]


def escribir_traza(base: Path, entradas: list[dict]) -> None:
    """Guarda base.log (legible) y base.json (completo) con el resumen de chequeos."""
    modelos = sorted({e["modelo"] for e in entradas})
    logs = [f"# Traza del orquestador · {', '.join(modelos)}"]
    for entrada in entradas:
        logs += bloque_de(entrada)
    total = sum(len(e["chequeos"]) for e in entradas)
    if total:
        aprobados = sum(c.startswith("✔") for e in entradas for c in e["chequeos"])
        logs.append(f"Resumen: {aprobados}/{total} chequeos con el comportamiento esperado.")
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".log").write_text("\n".join(logs) + "\n", encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(entradas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Traza guardada en {base.with_suffix('.json')} y {base.with_suffix('.log')}")


def unir_tandas(base: Path) -> int:
    """Une las tandas guardadas de a un escenario (base_esc1.json, base_esc2.json...) en base.log/.json."""
    partes = sorted(base.parent.glob(f"{base.name}_esc*.json"),
                    key=lambda p: int(p.stem.rsplit("_esc", 1)[1]))
    if not partes:
        print(f"No hay tandas para unir ({base.name}_esc*.json en {base.parent}).", file=sys.stderr)
        return 1
    entradas = [e for p in partes for e in json.loads(p.read_text(encoding="utf-8"))]
    print(f"Uniendo {len(partes)} tandas: {', '.join(p.name for p in partes)}")
    escribir_traza(base, entradas)
    print(Path(base.with_suffix(".log")).read_text(encoding="utf-8").splitlines()[-1])
    return 0


def mostrar_avance(nodo: str, cambios: dict) -> None:
    """Una línea por paso, para ver que el sistema está trabajando (y en qué)."""
    contribucion = (cambios.get("contribuciones") or [None])[0]
    detalle = contribucion.contenido if contribucion is not None else ""
    if nodo in ("investigador", "analista") and contribucion is not None:
        detalle = f"{len(contribucion.herramientas)} herramienta(s){'' if contribucion.ok else ', con errores'}"
    elif nodo == "sintesis":
        detalle = "respuesta redactada"
    print(f"   … {nodo}: {detalle[:110]}", flush=True)


async def correr(escenarios: list[Escenario], settings: Settings, guardar: Path | None) -> int:
    orquestador = await Orquestador.crear(settings)
    modelo = f"{settings.proveedor}/{settings.modelo}"
    print(f"Modelo: {modelo}\n")
    entradas: list[dict] = []
    for esc in escenarios:
        print(f"## {esc.titulo}\n{esc.descripcion}\n")
        resultado = await orquestador.consultar(esc.pregunta, al_avanzar=mostrar_avance)
        marcas = [f"{'✔' if chequeo(resultado) else '✘'} {texto}" for texto, chequeo in esc.chequeos]
        entrada = {"escenario": esc.titulo, "descripcion": esc.descripcion, "chequeos": marcas,
                   **resultado.model_dump()}
        print("\n".join(bloque_de(entrada)[3:]))
        entradas.append(entrada)
    total = sum(len(e["chequeos"]) for e in entradas)
    if total:  # una pregunta propia (--pregunta) no tiene chequeos
        aprobados = sum(c.startswith("✔") for e in entradas for c in e["chequeos"])
        print(f"Resumen: {aprobados}/{total} chequeos con el comportamiento esperado.")
    if guardar:
        escribir_traza(guardar, entradas)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CaroM - Orquestador multi-agente (demo)")
    parser.add_argument("--pregunta", help="Correr una sola pregunta propia en lugar de los escenarios")
    parser.add_argument("--guardar", type=Path, help="Ruta base para guardar la traza (.log y .json)")
    parser.add_argument("--proveedor", choices=["ollama", "groq", "openai", "anthropic"],
                        help="Proveedor del modelo (si no se indica, se usa LLM_PROVIDER del .env)")
    parser.add_argument("--modelo", help="Modelo (si no se indica, el del .env o el del proveedor)")
    parser.add_argument("--escenario", type=int, choices=range(1, len(ESCENARIOS) + 1), metavar="N",
                        help=f"Correr sólo el escenario N (1 a {len(ESCENARIOS)}): tandas cortas para PCs "
                             "que se exigen mucho con el modelo local. Con --guardar BASE, guarda BASE_escN")
    parser.add_argument("--unir", type=Path, metavar="BASE",
                        help="Unir las tandas BASE_esc1, BASE_esc2... en BASE.log y BASE.json (no usa el modelo)")
    args = parser.parse_args(argv)

    if sys.platform == "win32":  # tildes y flechas en la consola de Windows
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.unir:
        return unir_tandas(args.unir)

    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"))
    settings = Settings.from_env(proveedor=args.proveedor, modelo=args.modelo)
    escenarios = [Escenario("Pregunta propia", "", args.pregunta)] if args.pregunta else ESCENARIOS
    guardar = args.guardar
    if args.escenario and not args.pregunta:
        escenarios = [ESCENARIOS[args.escenario - 1]]
        if guardar:
            guardar = guardar.with_name(f"{guardar.name}_esc{args.escenario}")
    try:
        return asyncio.run(correr(escenarios, settings, guardar))
    except MissingAPIKeyError as e:
        print(f"\n{e}", file=sys.stderr)
        return 2
    except ServicioError as e:
        pista = ("¿Está abierto Ollama? Probá `ollama list` en otra terminal."
                 if settings.proveedor == "ollama"
                 else "Revisá la API key en el .env y, si el error es 429, el límite de uso del plan gratuito.")
        print(f"\n{e}\n{pista}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

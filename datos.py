"""Base de conocimiento simulada de "TecnoSur", una tienda FICTICIA de accesorios de computación.

Es la "fuente externa" que consulta el Agente de Investigación: una base SQLite
real (acceso asíncrono con aiosqlite), creada automáticamente la primera vez a
partir de los datos de este archivo. Los datos son inventados para el ejercicio.

Tiene dos dominios distintos, para que una pregunta necesite a los dos especialistas:
- Opiniones: reseñas de clientes (texto + estrellas).
- Comercial: ventas y devoluciones mensuales (junio a noviembre de 2026) y stock actual.

Datos pensados para las pruebas:
- Webcam HD: buenas reseñas y ventas en alza, con poco stock (conviene reponer).
- Hub USB-C: malas reseñas, ventas en baja y muchas devoluciones.
- Dos productos "Auriculares": obligan a aclarar a cuál se refiere el usuario.
- Pregunta con premisa falsa: "¿por qué cayeron las ventas de la Webcam HD?" (subieron).
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import aiosqlite

ESQUEMA = """
CREATE TABLE productos (
    producto_id TEXT PRIMARY KEY,
    nombre      TEXT NOT NULL,
    categoria   TEXT NOT NULL,
    precio      INTEGER NOT NULL,
    stock       INTEGER NOT NULL
);
CREATE TABLE resenas (
    resena_id   INTEGER PRIMARY KEY,
    producto_id TEXT NOT NULL REFERENCES productos(producto_id),
    fecha       TEXT NOT NULL,
    estrellas   INTEGER NOT NULL CHECK (estrellas BETWEEN 1 AND 5),
    texto       TEXT NOT NULL
);
CREATE TABLE ventas (
    producto_id  TEXT NOT NULL REFERENCES productos(producto_id),
    mes          TEXT NOT NULL,
    unidades     INTEGER NOT NULL,
    devoluciones INTEGER NOT NULL,
    PRIMARY KEY (producto_id, mes)
);
"""

PRODUCTOS = [
    ("P01", "Webcam HD", "video", 6200, 30),
    ("P02", "Hub USB-C 7 en 1", "conectividad", 5900, 45),
    ("P03", "Auriculares con micrófono", "audio", 7200, 20),
    ("P04", "Auriculares inalámbricos BT", "audio", 11500, 8),
    ("P05", "Pad para mouse", "accesorios", 1200, 100),
    ("P06", "Teclado mecánico", "periféricos", 14800, 12),
]

MESES = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]

# (unidades por mes, devoluciones por mes), en el orden de MESES
VENTAS = {
    "P01": ([18, 21, 25, 29, 34, 41], [1, 1, 0, 2, 1, 1]),
    "P02": ([30, 27, 22, 19, 15, 12], [3, 4, 3, 4, 3, 3]),
    "P03": ([14, 15, 13, 16, 15, 14], [0, 1, 0, 0, 1, 0]),
    "P04": ([9, 11, 12, 10, 13, 15], [1, 0, 2, 1, 1, 1]),
    "P05": ([40, 38, 42, 41, 39, 43], [0, 0, 1, 0, 0, 0]),
    "P06": ([6, 7, 5, 8, 9, 8], [0, 0, 1, 0, 0, 1]),
}

RESENAS = {
    "P01": [
        ("2026-06-12", 5, "Excelente imagen, muy nítida incluso con poca luz. La recomiendo."),
        ("2026-07-03", 5, "Funciona bien desde el primer día, la instalación fue rápida."),
        ("2026-07-28", 4, "Buena calidad de imagen; el micrófono es correcto."),
        ("2026-08-19", 4, "Buena relación precio-calidad. Conforme con la compra."),
        ("2026-09-07", 5, "Perfecta para las reuniones de trabajo, se ve muy bien."),
        ("2026-09-30", 3, "La imagen es buena pero el clip para el monitor es frágil."),
        ("2026-10-21", 4, "Muy buena, aunque el cable podría ser más largo."),
        ("2026-11-14", 2, "El micrófono tiene ruido y el enfoque es lento."),
    ],
    "P02": [
        ("2026-06-09", 2, "Se calienta mucho y a veces se desconecta el monitor."),
        ("2026-07-15", 1, "Dejó de funcionar a las dos semanas. Lo devolví."),
        ("2026-08-02", 2, "El puerto HDMI falla seguido; una decepción."),
        ("2026-08-30", 3, "Cumple para cargar, pero los puertos USB son lentos."),
        ("2026-09-22", 1, "Malo: se desconecta todo el tiempo. No lo recomiendo."),
        ("2026-10-11", 2, "Se calienta y el lector de tarjetas no anda."),
        ("2026-11-05", 4, "Para uso básico está bien, buena terminación."),
    ],
    "P03": [
        ("2026-06-20", 5, "Muy cómodos y el micrófono se escucha claro. Excelente."),
        ("2026-08-08", 4, "Buena calidad de sonido para el precio."),
        ("2026-09-01", 4, "Cómodos para usar todo el día."),
        ("2026-10-02", 3, "El sonido es correcto, pero el cable es corto."),
        ("2026-11-18", 5, "Los recomiendo, perfectos para llamadas."),
    ],
    "P04": [
        ("2026-06-25", 4, "Buena batería y conexión estable."),
        ("2026-07-19", 2, "Se desconecta del celular cada tanto."),
        ("2026-08-24", 5, "Excelente sonido, muy cómodos."),
        ("2026-09-16", 3, "Bien en general, pero la carga es lenta."),
        ("2026-10-27", 4, "Buena calidad, los recomiendo."),
        ("2026-11-21", 2, "El micrófono es malo para llamadas."),
    ],
    "P05": [
        ("2026-07-10", 5, "Excelente, buena superficie."),
        ("2026-08-14", 4, "Bueno y económico."),
        ("2026-09-25", 5, "Perfecto, no se mueve."),
        ("2026-11-02", 4, "Cumple, buena calidad."),
    ],
    "P06": [
        ("2026-06-30", 5, "Excelente teclado, muy buena respuesta."),
        ("2026-08-05", 4, "Buena calidad, algo ruidoso."),
        ("2026-09-12", 5, "Lo recomiendo, perfecto para programar."),
        ("2026-10-30", 3, "Bueno, pero las teclas hacen mucho ruido."),
    ],
}


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes: 'Micrófono' -> 'microfono'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sin_tildes.lower().strip()


class TiendaDB:
    """Acceso asíncrono (aiosqlite) a la base de conocimiento de la tienda."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    async def inicializar(self) -> None:
        """Crea la base con los datos de ejemplo si todavía no existe."""
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.path) as db:
            await db.executescript(ESQUEMA)
            await db.executemany("INSERT INTO productos VALUES (?, ?, ?, ?, ?)", PRODUCTOS)
            await db.executemany(
                "INSERT INTO resenas (producto_id, fecha, estrellas, texto) VALUES (?, ?, ?, ?)",
                [(pid, *r) for pid, lista in RESENAS.items() for r in lista],
            )
            await db.executemany(
                "INSERT INTO ventas VALUES (?, ?, ?, ?)",
                [(pid, mes, u, d) for pid, (unidades, devs) in VENTAS.items()
                 for mes, u, d in zip(MESES, unidades, devs, strict=True)],
            )
            await db.commit()

    async def _consultar(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(sql, params) as cursor:
                return [dict(fila) for fila in await cursor.fetchall()]

    async def buscar_productos(self, nombre: str) -> list[dict[str, Any]]:
        """Productos cuyo nombre contiene TODAS las palabras buscadas (sin tildes ni mayúsculas)."""
        palabras = [p for p in normalizar(nombre).replace("-", " ").split() if len(p) > 1]
        if not palabras:
            return []
        productos = await self._consultar(
            "SELECT producto_id, nombre, categoria, precio FROM productos ORDER BY producto_id")
        return [p for p in productos if all(w in normalizar(p["nombre"]) for w in palabras)]

    async def producto(self, producto_id: str) -> dict[str, Any] | None:
        filas = await self._consultar("SELECT * FROM productos WHERE producto_id = ?",
                                      (producto_id.upper(),))
        return filas[0] if filas else None

    async def resenas(self, producto_id: str) -> list[dict[str, Any]]:
        return await self._consultar(
            "SELECT fecha, estrellas, texto FROM resenas WHERE producto_id = ? ORDER BY fecha",
            (producto_id.upper(),))

    async def ventas(self, producto_id: str, meses: int) -> list[dict[str, Any]]:
        filas = await self._consultar(
            "SELECT mes, unidades, devoluciones FROM ventas WHERE producto_id = ? "
            "ORDER BY mes DESC LIMIT ?", (producto_id.upper(), meses))
        return list(reversed(filas))

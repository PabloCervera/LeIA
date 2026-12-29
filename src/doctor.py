"""Comprobación de humo contra el proveedor del modelo: `python -m src.doctor`.

Existe por un fallo concreto de este proyecto: la suite entera es offline, así que
seguía en verde (367 tests) mientras `--analyze` no funcionaba. Un modelo retirado
por el proveedor, un parámetro que dejó de aceptarse, un presupuesto de tokens que
ya no alcanza... nada de eso lo ve un test offline, y todo aparece como un error
que no nombra la causa (un 404 que no dice qué modelo, un `json_validate_failed`
que habla de JSON cuando el problema eran los tokens).

Cuatro comprobaciones, de la más barata a la más cara:

1. Hay clave de API configurada.
2. `GROQ_MODEL` existe en la lista de modelos que Groq sirve hoy.
3. El modelo genera un JSON mínimo con la configuración real (modo JSON, esfuerzo
   de razonamiento y tope de tokens del proyecto).
4. El Extractor entiende el esquema de estados sobre un paper sintético que niega
   expresamente publicar el código. Es la única que cuesta ~1.300 tokens.

Sale con código 1 si algo FALLA, para poder usarlo en CI. Un AVISO no hace fallar:
es algo raro pero no bloqueante (por ejemplo, que el modelo etiquete distinto lo
esperado, pero devolviendo el formato correcto).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

from src.llm.groq_client import GroqClient, GroqError, GroqNotConfiguredError

OK, AVISO, FALLO = "OK", "AVISO", "FALLO"


@dataclass(frozen=True)
class Comprobacion:
    """El resultado de una comprobación y lo que hay que saber de ella."""

    nombre: str
    estado: str
    detalle: str


# Paper sintético de tres páginas: dos datos reportados y dos negados expresamente.
# Con tan poco texto, la recuperación devuelve todo y no hace falta un embedder real.
_PAGINAS = (
    "Training details. We train with Adam, learning rate 1e-4, batch size 8 for 20 "
    "epochs on two NVIDIA RTX 3090 GPUs.",
    "Results are reported as point estimates. We do not report standard deviations or "
    "confidence intervals, since we ran a single training run per configuration.",
    "Reproducibility. The authors state that the code will not be released due to "
    "licensing restrictions of the industrial partner.",
)


def comprobar(construir_llm=GroqClient, con_llm: bool = True) -> list[Comprobacion]:
    """Ejecuta las comprobaciones y devuelve sus resultados, en orden.

    Se detiene en cuanto una condición previa falla (sin clave no hay nada más que
    probar). `construir_llm` se inyecta para poder probar esto sin red.
    """
    resultados: list[Comprobacion] = []

    try:
        llm = construir_llm()
    except GroqNotConfiguredError as error:
        return [Comprobacion("Clave de API", FALLO, str(error))]
    resultados.append(Comprobacion("Clave de API", OK, "configurada"))

    try:
        modelos = llm.list_models()
    except GroqError as error:
        resultados.append(Comprobacion("Lista de modelos", FALLO, str(error)))
        return resultados

    if llm.model in modelos:
        resultados.append(Comprobacion("Modelo configurado", OK, f"{llm.model} existe"))
    else:
        parecidos = [m for m in modelos if "whisper" not in m and "orpheus" not in m and "guard" not in m]
        resultados.append(
            Comprobacion(
                "Modelo configurado",
                FALLO,
                f"{llm.model!r} NO está entre los {len(modelos)} modelos que Groq sirve hoy. "
                f"¿Lo han retirado? Cambia GROQ_MODEL. Opciones: {', '.join(parecidos[:8])}",
            )
        )
        return resultados

    if not con_llm:
        return resultados

    resultados.append(_json_minimo(llm))
    if resultados[-1].estado != FALLO:
        resultados.append(_extractor(llm))
    return resultados


def _json_minimo(llm) -> Comprobacion:
    """El modelo genera un JSON válido con la configuración real del proyecto."""
    try:
        texto = llm.chat(
            [
                {"role": "system", "content": "Devuelve únicamente un objeto JSON."},
                {"role": "user", "content": 'Devuelve {"ok": true}.'},
            ],
            json_mode=True,
        )
        json.loads(texto)
    except GroqError as error:
        return Comprobacion(
            "JSON mínimo",
            FALLO,
            f"{error}. Si dice json_validate_failed con un modelo que razona, el tope de "
            "tokens (GROQ_MAX_TOKENS) puede ser demasiado bajo: el razonamiento sale del mismo presupuesto.",
        )
    except json.JSONDecodeError:
        return Comprobacion("JSON mínimo", FALLO, f"la respuesta no es JSON: {texto[:80]!r}")
    return Comprobacion("JSON mínimo", OK, f"modo JSON funciona ({llm.usage.total_tokens} tokens)")


def _extractor(llm) -> Comprobacion:
    """El Extractor entiende el esquema de estados sobre un paper sintético."""
    from src.agents.extractor import GROUPS, _extract_group
    from src.embeddings.embedder import FakeEmbedder
    from src.ingest.chunker import Chunk
    from src.vectorstore.chroma_store import ChromaStore

    store = ChromaStore(embedder=FakeEmbedder(8), in_memory=True)
    store.replace_paper(
        "doctor",
        [
            Chunk(id=f"doctor::p{i + 1}::c0", paper_id="doctor", text=t, page=i + 1, section="body", chunk_index=i)
            for i, t in enumerate(_PAGINAS)
        ],
    )
    grupo = next(g for g in GROUPS if "code_availability" in g.fields)

    try:
        campos, formato_ok = _extract_group(grupo, "doctor", store, llm)
    except GroqError as error:
        return Comprobacion("Extractor", FALLO, str(error))

    if not formato_ok:
        return Comprobacion("Extractor", FALLO, "el modelo no devolvió el esquema {estado, valor} que se le pide")

    codigo = campos.get("code_availability")
    if codigo is None or codigo.estado != "negado":
        visto = "ausente" if codigo is None else codigo.estado
        return Comprobacion(
            "Extractor",
            AVISO,
            f"formato correcto, pero el paper dice que NO publica el código y salió {visto!r}, no 'negado'",
        )
    return Comprobacion("Extractor", OK, f"esquema correcto y negación detectada ({llm.usage.total_tokens} tokens en total)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comprueba que LeIA puede hablar con el proveedor del modelo")
    parser.add_argument(
        "--sin-llm", action="store_true", help="Solo clave y lista de modelos: no gasta tokens"
    )
    args = parser.parse_args(argv)

    # La consola de Windows usa cp1252 al redirigir, y un detalle con una tilde o
    # un carácter raro no debe tumbar el informe (ver `configurar_salida_utf8` en
    # ingest_cli.py, que nació del mismo fallo).
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8", errors="replace")

    resultados = comprobar(con_llm=not args.sin_llm)
    for r in resultados:
        print(f"  [{r.estado:<5}] {r.nombre}: {r.detalle}")

    fallos = [r for r in resultados if r.estado == FALLO]
    print()
    print("Todo en orden." if not fallos else f"{len(fallos)} comprobación(es) FALLAN.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())

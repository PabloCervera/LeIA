"""Experimento de cifras inyectadas: ¿cuántas falsificaciones detecta el Verificador?

`python -m evals.inject_figures` toma los informes guardados (`--analyze`), fabrica
afirmaciones falsas a partir de las correctas y mide dos cosas, sin gastar una sola
llamada al LLM:

- DETECCIÓN: de las falsificaciones, cuántas marca el Verificador (como `dudoso` o
  `sospechoso`).
- FALSAS ALARMAS: de las afirmaciones correctas, cuántas marca.

Seis tipos de falsificación, de más fácil a más difícil de ver con una comparación
léxica:

  A  cifra que no existe en el paper.
  B  cifra real, pero de otro sitio del paper (mismo formato).
  C  subcadena de una cifra real ("0.95" dentro de "10.952").
  D  dos métricas con las cifras intercambiadas ("MAE 2.59, RMSE 3.72").
  E  entero corto (épocas, batch) que no figura en el paper.

Se compara con el Verificador anterior, que solo comprobaba cifras de 3 o más
caracteres por subcadena. Semilla fija para que el resultado se reproduzca.

Límite que conviene decir: B es casi imposible de detectar con una comparación
léxica, porque la cifra SÍ está en el paper; solo se caza cuando lleva una sigla
al lado. Y D tiene pocos casos, porque pocas afirmaciones tienen dos métricas.
"""
from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass

from src.agents.evidence import (
    appears_exactly,
    appears_in,
    extract_checkable,
    extract_short_numbers,
    sigla_cifra_pairs,
)
from src.agents.extractor import SourcedItem
from src.agents.verifier import VerificationStatus, verify_claim

SEMILLA = 20261229
POR_TIPO = 14
_NUMERO = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")


@dataclass(frozen=True)
class Afirmacion:
    """Una afirmación correcta de un informe, con el texto del paper que la respalda."""

    paper_id: str
    campo: str
    valor: str
    texto: str


@dataclass(frozen=True)
class Falsificacion:
    tipo: str
    valor: str
    texto: str


def estado(valor: str, texto: str) -> str:
    """Veredicto del Verificador actual."""
    return verify_claim("x", SourcedItem(valor, (1,)), texto).status.value


def estado_anterior(valor: str, texto: str) -> str:
    """Lo que decía el Verificador antes: solo `extract_checkable` y subcadena."""
    tokens = extract_checkable(valor)
    if not tokens:
        return VerificationStatus.NO_VERIFICABLE.value
    falta = any(not appears_in(t, texto) for t in tokens)
    return VerificationStatus.SOSPECHOSO.value if falta else VerificationStatus.VERIFICADO.value


def _reemplaza(valor: str, viejo: str, nuevo: str) -> str:
    return valor.replace(viejo, nuevo, 1)


def fabricar(afirmaciones: list[Afirmacion], semilla: int = SEMILLA, por_tipo: int = POR_TIPO) -> list[Falsificacion]:
    """Fabrica falsificaciones de los cinco tipos a partir de afirmaciones correctas."""
    azar = random.Random(semilla)
    barajadas = list(afirmaciones)
    azar.shuffle(barajadas)
    salida: dict[str, list[Falsificacion]] = {t: [] for t in "ABCDE"}

    for a in barajadas:
        numeros = _NUMERO.findall(a.valor)
        fuertes = [n for n in numeros if len(n) >= 3 or "." in n]
        propios = list(dict.fromkeys(_NUMERO.findall(a.texto)))

        if fuertes and len(salida["A"]) < por_tipo:
            v = fuertes[0]
            decimales = len(v.split(".")[1]) if "." in v else 0
            for _ in range(200):
                cand = f"{azar.uniform(1, 99):.{decimales}f}" if decimales else str(azar.randint(100, 9999))
                if not appears_in(cand, a.texto):
                    break
            else:
                cand = None
            if cand:
                salida["A"].append(Falsificacion("A", _reemplaza(a.valor, v, cand), a.texto))

        if numeros and len(salida["B"]) < por_tipo:
            v = numeros[0]
            otros = [p for p in propios if p != v and ("." in p) == ("." in v) and len(p) == len(v)]
            if otros:
                salida["B"].append(Falsificacion("B", _reemplaza(a.valor, v, azar.choice(otros)), a.texto))

        largos = [p for p in propios if len(p) >= 5 and "." in p]
        if fuertes and largos and len(salida["C"]) < por_tipo:
            base = azar.choice(largos)
            cand = base[1:-1] if len(base) > 5 else base[1:]
            if re.fullmatch(r"\d+(?:\.\d+)?", cand) and not appears_exactly(cand, a.texto):
                salida["C"].append(Falsificacion("C", _reemplaza(a.valor, fuertes[0], cand), a.texto))

        pares = sigla_cifra_pairs(a.valor)
        if len(pares) >= 2 and pares[0][1] != pares[1][1] and len(salida["D"]) < por_tipo:
            (_, c1), (_, c2) = pares[0], pares[1]
            salida["D"].append(Falsificacion("D", a.valor.replace(c1, "\0", 1).replace(c2, c1, 1).replace("\0", c2, 1), a.texto))

        cortos = extract_short_numbers(a.valor)
        if cortos and len(salida["E"]) < por_tipo:
            v = cortos[0]
            for _ in range(300):
                cand = str(azar.randint(11, 99))
                if cand != v and not appears_exactly(cand, a.texto):
                    break
            else:
                cand = None
            if cand:
                nuevo = re.sub(r"(?<![\w.,])" + re.escape(v) + r"(?!\w)", cand, a.valor, count=1)
                if nuevo != a.valor:
                    salida["E"].append(Falsificacion("E", nuevo, a.texto))

    return [f for lista in salida.values() for f in lista]


def evaluar(afirmaciones: list[Afirmacion], falsas: list[Falsificacion]) -> dict:
    """Detección por tipo y falsas alarmas, con el Verificador anterior y el actual."""
    def marcada(fn, valor: str, texto: str) -> bool:
        return fn(valor, texto) in ("dudoso", "sospechoso")

    por_tipo: dict[str, dict] = {}
    for tipo in sorted({f.tipo for f in falsas}):
        lista = [f for f in falsas if f.tipo == tipo]
        por_tipo[tipo] = {
            "n": len(lista),
            "antes": sum(marcada(estado_anterior, f.valor, f.texto) for f in lista),
            "ahora": sum(marcada(estado, f.valor, f.texto) for f in lista),
        }
    return {
        "por_tipo": por_tipo,
        "total": len(falsas),
        "antes": sum(t["antes"] for t in por_tipo.values()),
        "ahora": sum(t["ahora"] for t in por_tipo.values()),
        "afirmaciones": len(afirmaciones),
        "alarmas_antes": sum(marcada(estado_anterior, a.valor, a.texto) for a in afirmaciones),
        "alarmas_ahora": sum(marcada(estado, a.valor, a.texto) for a in afirmaciones),
    }


def imprimir(r: dict) -> None:
    print(f"\nFalsas alarmas sobre {r['afirmaciones']} afirmaciones correctas: "
          f"{r['alarmas_antes']} -> {r['alarmas_ahora']}  "
          f"({r['alarmas_antes'] / r['afirmaciones']:.0%} -> {r['alarmas_ahora'] / r['afirmaciones']:.0%})")
    print("\nDetección de cifras falsas inyectadas (dudoso o sospechoso):")
    for tipo, d in r["por_tipo"].items():
        print(f"  {tipo}  n={d['n']:<3} antes {d['antes']:>2}/{d['n']} ({d['antes'] / d['n']:.0%})   ahora {d['ahora']:>2}/{d['n']} ({d['ahora'] / d['n']:.0%})")
    print(f"  TOTAL n={r['total']:<3} antes {r['antes']:>2}/{r['total']} ({r['antes'] / r['total']:.0%})   ahora {r['ahora']:>2}/{r['total']} ({r['ahora'] / r['total']:.0%})")


def _cargar_afirmaciones() -> list[Afirmacion]:
    from src.agents.verifier import _sourced_items, _whole_paper_text
    from src.analysis_store import load_extraction
    from src.config import EXTRACTIONS_DIR
    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.vectorstore.chroma_store import ChromaStore

    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    afirmaciones: list[Afirmacion] = []
    for fichero in sorted(EXTRACTIONS_DIR.glob("*.json")):
        extraccion = load_extraction(fichero.stem).extraction
        texto = _whole_paper_text(store, fichero.stem)
        for campo, item in _sourced_items(extraccion):
            if item.estado == "reportado" and (extract_checkable(item.value) or extract_short_numbers(item.value)):
                afirmaciones.append(Afirmacion(fichero.stem, campo, item.value, texto))
    return afirmaciones


def main() -> None:
    parser = argparse.ArgumentParser(description="Cifras falsas inyectadas contra el Verificador (sin LLM)")
    parser.add_argument("--seed", type=int, default=SEMILLA)
    parser.add_argument("--per-type", type=int, default=POR_TIPO)
    args = parser.parse_args()

    afirmaciones = _cargar_afirmaciones()
    if not afirmaciones:
        raise SystemExit("No hay informes guardados: ejecuta --analyze sobre algún paper antes.")
    imprimir(evaluar(afirmaciones, fabricar(afirmaciones, args.seed, args.per_type)))


if __name__ == "__main__":
    main()

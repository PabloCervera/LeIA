"""Convierte QASPER (Allen AI) al formato de dataset dorado del proyecto y
construye los `Paper` para poder ingestarlo. Aporta el volumen que el dataset
anotado a mano no puede dar: cientos de papers en vez de uno.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.ingest.parser import Page, Paper

# QASPER marca así la evidencia que es una tabla o una figura, no texto. No se
# puede localizar en ninguna sección, así que esos casos se descartan.
_FLOAT_PREFIX = "FLOAT SELECTED"


@dataclass(frozen=True)
class QasperCase:
    """Una pregunta de QASPER ya traducida a nuestro vocabulario.

    `expected_pages` son índices de sección, no páginas de un PDF: ver
    `paper_to_pages` para por qué una sección hace de página.
    """

    question_id: str
    question: str
    should_answer: bool
    reference_answer: str
    expected_pages: tuple[int, ...]


def load_qasper(path: str | Path) -> dict:
    """Lee un fichero de QASPER, cuyas claves son ids de arXiv."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paper_to_pages(paper: dict) -> list[Page]:
    """Convierte el `full_text` de QASPER en páginas, una por sección.

    QASPER no tiene páginas: viene por secciones y párrafos. Se usa la sección
    como unidad citable porque es lo más parecido que hay a una página — un
    trozo contiguo y numerable al que se puede apuntar — y porque la evidencia
    anotada viene en párrafos, que sí caen dentro de una sección concreta.
    El título de la sección se incluye en el texto: es señal útil para el
    buscador, que sin él no vería nunca la palabra "Results".
    """
    pages: list[Page] = []
    for index, section in enumerate(paper["full_text"], start=1):
        name = section.get("section_name") or ""
        body = "\n\n".join(section.get("paragraphs") or [])
        text = f"{name}\n\n{body}".strip()
        if text:
            pages.append(Page(page_number=index, text=text))
    return pages


def _paragraph_index(paper: dict) -> dict[str, int]:
    """Mapa de párrafo -> número de sección, para localizar la evidencia."""
    index: dict[str, int] = {}
    for position, section in enumerate(paper["full_text"], start=1):
        for paragraph in section.get("paragraphs") or []:
            index.setdefault(paragraph, position)
    return index


def _answer_text(answer: dict) -> str:
    """Texto de referencia de una respuesta, sea del tipo que sea.

    QASPER tiene tres formas de responder y solo una está rellena en cada
    caso: un sí/no, unos fragmentos extraídos del paper, o una redacción libre.
    """
    if answer.get("free_form_answer"):
        return answer["free_form_answer"]
    if answer.get("extractive_spans"):
        return "; ".join(answer["extractive_spans"])
    if answer.get("yes_no") is not None:
        return "Yes" if answer["yes_no"] else "No"
    return ""


def convert_question(qa: dict, paragraphs: dict[str, int]) -> QasperCase | None:
    """Traduce una pregunta de QASPER a un caso nuestro, o None si no sirve.

    Se descarta una pregunta cuando los anotadores no se ponen de acuerdo en
    si es contestable, o cuando la evidencia son solo tablas y figuras: en los
    dos casos no hay una respuesta correcta clara contra la que medir, y un
    caso ambiguo en el dataset dorado mide ruido, no calidad.
    """
    answers = [a["answer"] for a in qa.get("answers", [])]
    if not answers:
        return None

    unanswerable = [a.get("unanswerable", False) for a in answers]

    if all(unanswerable):
        return QasperCase(
            question_id=qa["question_id"],
            question=qa["question"],
            should_answer=False,
            reference_answer="Los anotadores de QASPER marcaron esta pregunta como no contestable con el contenido del paper.",
            expected_pages=(),
        )
    if any(unanswerable):
        return None  # anotadores en desacuerdo

    pages: set[int] = set()
    for answer in answers:
        for evidence in answer.get("evidence") or []:
            if evidence.startswith(_FLOAT_PREFIX):
                continue
            section = paragraphs.get(evidence)
            if section is not None:
                pages.add(section)

    if not pages:
        return None  # evidencia solo en tablas/figuras, o no localizable

    reference = next((_answer_text(a) for a in answers if _answer_text(a)), "")
    if not reference:
        return None

    return QasperCase(
        question_id=qa["question_id"],
        question=qa["question"],
        should_answer=True,
        reference_answer=reference,
        expected_pages=tuple(sorted(pages)),
    )


def convert_paper(arxiv_id: str, paper: dict) -> dict | None:
    """Construye el dataset dorado de un paper, o None si no deja casos útiles.

    Los casos salen marcados como `retrieval_only`: la respuesta de referencia
    está en inglés y el sistema responde en castellano, así que comparar
    subcadenas no diría nada. Se puntúan por las páginas que recuperan, y el
    texto lo juzgará Ragas semánticamente con `reference_answer`.
    """
    paragraphs = _paragraph_index(paper)
    cases = [convert_question(qa, paragraphs) for qa in paper.get("qas", [])]
    usable = [case for case in cases if case is not None]
    if not usable:
        return None

    return {
        "paper": {
            "paper_id": f"qasper-{arxiv_id}",
            "title": paper.get("title", ""),
            "source_pdf": f"arXiv:{arxiv_id}",
            "notes": (
                "Generado automaticamente desde QASPER (Allen AI) v0.3. Las "
                "'paginas' son indices de seccion, no paginas de un PDF."
            ),
        },
        "cases": [
            {
                "id": case.question_id,
                "question": case.question,
                "should_answer": case.should_answer,
                "expected_pages": list(case.expected_pages),
                "must_include": [],
                "retrieval_only": True,
                "reference_answer": case.reference_answer,
            }
            for case in usable
        ],
    }


def build_paper(arxiv_id: str, paper: dict) -> Paper:
    """Construye el `Paper` ingestable de un artículo de QASPER.

    Reutiliza el mismo `Paper` que produce el parser de PDFs, así que el resto
    del pipeline (Chunker, embeddings, store) funciona sin cambios.
    """
    return Paper(
        paper_id=f"qasper-{arxiv_id}",
        title=paper.get("title", ""),
        page_list=paper_to_pages(paper),
    )

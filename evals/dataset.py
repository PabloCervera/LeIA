"""Carga y valida los datasets dorados de evaluación: preguntas sobre un paper
con la respuesta correcta anotada a mano. Es la vara de medir del Sprint 3, así
que un dataset mal escrito tiene que fallar aquí y no falsear una métrica.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


class GoldenDatasetError(ValueError):
    """El fichero del dataset dorado no cumple el formato esperado.

    Hereda de ValueError y no de Exception a secas porque siempre es lo mismo:
    un valor mal puesto en el JSON, escrito a mano por una persona.
    """


@dataclass(frozen=True)
class GoldenCase:
    """Una pregunta con lo que se considera una respuesta correcta.

    Se separa a propósito lo que se puntúa de forma determinista
    (`expected_pages`, `must_include`, `should_answer`) de `reference_answer`,
    que hoy es solo documentación y será el ground truth de Ragas en el paso 4.
    """

    id: str
    question: str
    should_answer: bool
    reference_answer: str
    expected_pages: tuple[int, ...] = ()
    must_include: tuple[str, ...] = ()
    extractor_field: str | None = None
    retrieval_only: bool = False
    notes: str | None = None

    @property
    def is_negative(self) -> bool:
        """True si la respuesta correcta es admitir que el paper no lo dice.

        Estos casos son la mitad del valor del dataset: miden que el sistema
        no invente, que es un fallo que ningún test unitario puede ver.
        """
        return not self.should_answer


@dataclass(frozen=True)
class GoldenDataset:
    """Todos los casos anotados sobre un mismo paper."""

    paper_id: str
    title: str
    source_pdf: str
    cases: tuple[GoldenCase, ...] = ()

    def __len__(self) -> int:
        """Número de casos, para poder hacer `len(dataset)` sin ceremonia."""
        return len(self.cases)

    @property
    def negatives(self) -> tuple[GoldenCase, ...]:
        """Casos cuya respuesta correcta es 'el paper no lo dice'."""
        return tuple(case for case in self.cases if case.is_negative)


def _require(condition: bool, message: str) -> None:
    """Lanza `GoldenDatasetError` si la condición no se cumple.

    Evita repetir el mismo `if ...: raise ...` en cada comprobación de abajo.
    """
    if not condition:
        raise GoldenDatasetError(message)


def _build_case(raw: dict, index: int) -> GoldenCase:
    """Convierte un caso del JSON en un `GoldenCase` validado.

    `index` solo se usa para poder señalar la posición en el mensaje de error
    cuando el caso ni siquiera tiene un `id` legible.
    """
    case_id = raw.get("id")
    _require(bool(case_id), f"El caso en la posición {index} no tiene 'id'.")
    _require(bool(raw.get("question")), f"El caso '{case_id}' no tiene 'question'.")
    _require(
        isinstance(raw.get("should_answer"), bool),
        f"El caso '{case_id}' necesita 'should_answer' como booleano.",
    )
    _require(
        bool(raw.get("reference_answer")),
        f"El caso '{case_id}' no tiene 'reference_answer'. Aunque hoy no se"
        " puntúe, es el ground truth que necesitará Ragas.",
    )

    pages = tuple(raw.get("expected_pages") or ())
    keywords = tuple(raw.get("must_include") or ())

    _require(
        all(isinstance(page, int) and page > 0 for page in pages),
        f"El caso '{case_id}' tiene páginas no válidas: se numeran desde 1.",
    )

    # Un caso positivo sin nada que comprobar pasaría siempre, y un dataset que
    # siempre aprueba es peor que no tener dataset: da una falsa sensación de
    # cobertura. Uno negativo es al revés: no hay página buena que citar.
    if raw["should_answer"]:
        _require(
            bool(pages),
            f"El caso '{case_id}' espera respuesta pero no dice en qué páginas está.",
        )
        # Un caso 'retrieval_only' se puntúa solo por las páginas que recupera:
        # es lo que toca cuando la respuesta de referencia está en otro idioma
        # que la del sistema y comparar subcadenas no significa nada. Su texto
        # lo juzgará Ragas semánticamente, no este validador.
        _require(
            bool(keywords) or raw.get("retrieval_only", False),
            f"El caso '{case_id}' espera respuesta pero no tiene 'must_include'"
            " ni está marcado como 'retrieval_only': sin eso no hay nada que"
            " comprobar y el caso aprobaría siempre.",
        )
    else:
        _require(
            not pages and not keywords,
            f"El caso '{case_id}' no espera respuesta, así que no puede exigir"
            " páginas ni palabras clave.",
        )

    return GoldenCase(
        id=case_id,
        question=raw["question"],
        should_answer=raw["should_answer"],
        reference_answer=raw["reference_answer"],
        expected_pages=pages,
        must_include=keywords,
        extractor_field=raw.get("extractor_field"),
        retrieval_only=bool(raw.get("retrieval_only", False)),
        notes=raw.get("notes"),
    )


def load_golden_dataset(path: str | Path) -> GoldenDataset:
    """Lee un dataset dorado de disco y lo devuelve ya validado.

    Raises:
        FileNotFoundError: si `path` no existe.
        GoldenDatasetError: si el JSON está mal formado o algún caso incumple
            el formato (ids repetidos, campos que faltan, incoherencias).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el dataset dorado {path}.")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise GoldenDatasetError(f"El dataset {path} no es JSON válido: {error}") from error

    paper = raw.get("paper") or {}
    _require(bool(paper.get("paper_id")), f"El dataset {path} no declara 'paper.paper_id'.")

    raw_cases = raw.get("cases") or []
    _require(bool(raw_cases), f"El dataset {path} no tiene ni un caso.")

    cases = tuple(_build_case(case, index) for index, case in enumerate(raw_cases))

    ids = [case.id for case in cases]
    duplicates = {case_id for case_id in ids if ids.count(case_id) > 1}
    _require(not duplicates, f"Hay ids repetidos en {path}: {sorted(duplicates)}")

    return GoldenDataset(
        paper_id=paper["paper_id"],
        title=paper.get("title", ""),
        source_pdf=paper.get("source_pdf", ""),
        cases=cases,
    )


def load_all_golden_datasets(directory: str | Path | None = None) -> list[GoldenDataset]:
    """Carga todos los datasets dorados de una carpeta, ordenados por nombre.

    Por defecto lee `evals/golden/`. El orden es estable para que dos
    ejecuciones de las evals sean comparables entre sí.
    """
    directory = Path(directory) if directory is not None else GOLDEN_DIR
    # rglob y no glob: los datasets generados (QASPER) viven en subcarpetas
    # para no mezclarse con los anotados a mano.
    return [load_golden_dataset(path) for path in sorted(directory.rglob("*.json"))]

"""Tests del conversor de QASPER.

Los papers de prueba se construyen a mano con la forma real del dataset, así
que ningún test necesita el fichero de 11 MB descargado.
"""
import json

from evals.dataset import load_golden_dataset
from evals.qasper import (
    build_paper,
    convert_paper,
    convert_question,
    load_qasper,
    paper_to_pages,
)


def make_paper(sections=None, qas=None) -> dict:
    """Paper de QASPER con la estructura mínima real."""
    return {
        "title": "Un paper de prueba",
        "abstract": "resumen",
        "full_text": sections
        if sections is not None
        else [
            {"section_name": "Introduction", "paragraphs": ["primer parrafo", "segundo parrafo"]},
            {"section_name": "Results", "paragraphs": ["obtuvimos 91.2 de F1"]},
        ],
        "qas": qas or [],
    }


def make_qa(question_id="q1", question="¿Y bien?", answers=None) -> dict:
    """Pregunta de QASPER con una o varias respuestas de anotadores."""
    return {"question_id": question_id, "question": question, "answers": answers or []}


def answer(unanswerable=False, evidence=(), free_form="", spans=(), yes_no=None) -> dict:
    """Respuesta de un anotador, con los campos que usa el conversor."""
    return {
        "answer": {
            "unanswerable": unanswerable,
            "evidence": list(evidence),
            "free_form_answer": free_form,
            "extractive_spans": list(spans),
            "yes_no": yes_no,
        }
    }


# --- paginado sintético -------------------------------------------------------


def test_each_section_becomes_a_page() -> None:
    """QASPER no tiene páginas: la sección es la unidad citable más parecida."""
    pages = paper_to_pages(make_paper())

    assert [p.page_number for p in pages] == [1, 2]


def test_the_section_name_is_part_of_the_page_text() -> None:
    """Sin el título, el buscador nunca vería la palabra 'Results'."""
    pages = paper_to_pages(make_paper())

    assert pages[1].text.startswith("Results")
    assert "91.2" in pages[1].text


def test_empty_sections_do_not_become_pages() -> None:
    """Una sección vacía desplazaría la numeración del resto sin aportar nada."""
    sections = [
        {"section_name": "", "paragraphs": []},
        {"section_name": "Results", "paragraphs": ["contenido"]},
    ]

    pages = paper_to_pages(make_paper(sections=sections))

    assert len(pages) == 1
    assert "Results" in pages[0].text


def test_build_paper_reuses_the_same_paper_type_as_the_pdf_parser() -> None:
    """Así el Chunker, los embeddings y el store funcionan sin tocar nada."""
    paper = build_paper("1234.5678", make_paper())

    assert paper.paper_id == "qasper-1234.5678"
    assert paper.title == "Un paper de prueba"
    assert len(paper.page_list) == 2


# --- conversión de preguntas --------------------------------------------------


def paragraphs_of(paper: dict) -> dict[str, int]:
    """Índice párrafo -> sección, como lo construye el conversor."""
    return {
        par: index
        for index, section in enumerate(paper["full_text"], start=1)
        for par in section["paragraphs"]
    }


def test_evidence_is_mapped_to_the_section_that_contains_it() -> None:
    paper = make_paper()
    qa = make_qa(answers=[answer(evidence=["obtuvimos 91.2 de F1"], free_form="91.2 de F1")])

    case = convert_question(qa, paragraphs_of(paper))

    assert case.expected_pages == (2,)
    assert case.should_answer is True


def test_evidence_from_several_annotators_is_merged() -> None:
    """Si dos anotadores señalan sitios distintos, los dos son válidos."""
    paper = make_paper()
    qa = make_qa(
        answers=[
            answer(evidence=["primer parrafo"], free_form="a"),
            answer(evidence=["obtuvimos 91.2 de F1"], free_form="b"),
        ]
    )

    case = convert_question(qa, paragraphs_of(paper))

    assert case.expected_pages == (1, 2)


def test_a_question_all_annotators_call_unanswerable_becomes_a_negative_case() -> None:
    """Son los casos más valiosos: anotados por expertos, miden alucinación."""
    qa = make_qa(answers=[answer(unanswerable=True), answer(unanswerable=True)])

    case = convert_question(qa, paragraphs_of(make_paper()))

    assert case.should_answer is False
    assert case.expected_pages == ()


def test_a_question_with_disagreeing_annotators_is_discarded() -> None:
    """Sin una respuesta correcta clara, el caso mide ruido y no calidad."""
    qa = make_qa(answers=[answer(unanswerable=True), answer(evidence=["primer parrafo"], free_form="x")])

    assert convert_question(qa, paragraphs_of(make_paper())) is None


def test_evidence_that_is_only_a_table_is_discarded() -> None:
    """No se puede localizar en ninguna sección: no hay página que exigir."""
    qa = make_qa(answers=[answer(evidence=["FLOAT SELECTED: Table 3: resultados"], free_form="x")])

    assert convert_question(qa, paragraphs_of(make_paper())) is None


def test_evidence_that_matches_no_paragraph_is_discarded() -> None:
    qa = make_qa(answers=[answer(evidence=["un parrafo que no esta en el paper"], free_form="x")])

    assert convert_question(qa, paragraphs_of(make_paper())) is None


def test_extractive_spans_are_used_when_there_is_no_free_form_answer() -> None:
    qa = make_qa(answers=[answer(evidence=["primer parrafo"], spans=["BERT", "RoBERTa"])])

    case = convert_question(qa, paragraphs_of(make_paper()))

    assert case.reference_answer == "BERT; RoBERTa"


def test_a_yes_no_answer_is_kept_as_reference() -> None:
    qa = make_qa(answers=[answer(evidence=["primer parrafo"], yes_no=True)])

    case = convert_question(qa, paragraphs_of(make_paper()))

    assert case.reference_answer == "Yes"


def test_a_question_without_any_answer_text_is_discarded() -> None:
    """Sin referencia no hay ground truth que darle a Ragas en el paso 4."""
    qa = make_qa(answers=[answer(evidence=["primer parrafo"])])

    assert convert_question(qa, paragraphs_of(make_paper())) is None


# --- dataset completo ---------------------------------------------------------


def test_a_converted_paper_passes_our_own_validator(tmp_path) -> None:
    """La comprobación que más vale: lo generado cumple el mismo formato que
    lo escrito a mano, y lo carga el mismo cargador."""
    paper = make_paper(
        qas=[
            make_qa("q1", "¿Qué F1 obtiene?", [answer(evidence=["obtuvimos 91.2 de F1"], free_form="91.2")]),
            make_qa("q2", "¿Cuánto costó?", [answer(unanswerable=True)]),
        ]
    )

    payload = convert_paper("1234.5678", paper)
    path = tmp_path / "qasper.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset = load_golden_dataset(path)

    assert dataset.paper_id == "qasper-1234.5678"
    assert len(dataset) == 2
    assert len(dataset.negatives) == 1


def test_converted_cases_are_marked_retrieval_only(tmp_path) -> None:
    """Su respuesta está en inglés y el sistema responde en castellano: no se
    pueden puntuar por subcadenas, solo por las páginas que recuperan."""
    paper = make_paper(
        qas=[make_qa("q1", "¿Qué F1?", [answer(evidence=["obtuvimos 91.2 de F1"], free_form="91.2")])]
    )

    payload = convert_paper("1234.5678", paper)
    path = tmp_path / "qasper.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    case = load_golden_dataset(path).cases[0]
    assert case.retrieval_only is True
    assert case.must_include == ()


def test_a_paper_without_usable_questions_is_skipped() -> None:
    """No merece la pena ingestar un paper del que no se puede medir nada."""
    paper = make_paper(qas=[make_qa("q1", "¿?", [answer(evidence=["FLOAT SELECTED: Table 1"])])])

    assert convert_paper("1234.5678", paper) is None


def test_load_qasper_reads_a_file_keyed_by_arxiv_id(tmp_path) -> None:
    path = tmp_path / "qasper-dev.json"
    path.write_text(json.dumps({"1234.5678": make_paper()}), encoding="utf-8")

    data = load_qasper(path)

    assert list(data) == ["1234.5678"]

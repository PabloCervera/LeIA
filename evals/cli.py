"""Punto de entrada de las evaluaciones: `python -m evals.cli`. Ejecuta los
datasets dorados contra el RAG real, imprime el resumen y guarda el resultado
en JSON para poder comparar dos ejecuciones separadas en el tiempo.
"""
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from evals.stats import con_intervalo
from evals.dataset import GoldenDatasetError, load_all_golden_datasets
from evals.runner import EvalReport, run_evaluation
from src.config import PROJECT_ROOT
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.llm.groq_client import GroqClient, GroqError
from src.vectorstore.chroma_store import ChromaStore

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def format_report(report: EvalReport) -> str:
    """Construye el resumen legible de una ejecución.

    Separa el resultado global de las tres métricas que explican *por qué*
    sale ese número: recuperación, negativas indebidas y alucinaciones.
    """
    lines = [
        f"\n=== {report.paper_id} ===",
        f"Casos superados:      {report.passed}/{report.total}  ({con_intervalo(report.passed, report.total)}, IC 95%)",
        f"Aciertos de página:   {con_intervalo(sum(1 for r in report.positives if r.page_hit), len(report.positives))}"
        f" sobre {len(report.positives)} positivos",
        f"Negativas indebidas:  {len(report.undue_refusals)}",
        f"Alucinaciones:        {len(report.hallucinations)} sobre {len(report.negatives)} negativos",
    ]

    fallos = [r for r in report.results if not r.passed]
    if fallos:
        lines.append("\nCasos fallados:")
        for result in fallos:
            lines.append(f"  [{result.case_id}] {result.failure_reason}")
            if result.expected_pages:
                lines.append(
                    f"      esperaba {list(result.expected_pages)}, "
                    f"recuperó {sorted(set(result.retrieved_pages))}"
                )

    return "\n".join(lines)


def save_report(report: EvalReport, path: Path) -> None:
    """Vuelca el informe completo a JSON, con las respuestas incluidas.

    Se guardan enteras a propósito: sin ellas no se puede entender más tarde
    por qué falló un caso sin volver a gastar llamadas al LLM.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "paper_id": report.paper_id,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total": report.total,
            "passed": report.passed,
            "page_hit_rate": round(report.page_hit_rate, 4),
            "undue_refusals": len(report.undue_refusals),
            "hallucinations": len(report.hallucinations),
        },
        "results": [asdict(result) for result in report.results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Ejecuta las evals y termina con código 1 si algún caso falla.

    El código de salida es lo que permitirá enchufar esto a CI en el paso 6
    sin tocar nada.
    """
    parser = argparse.ArgumentParser(description="Evaluación de LeIA contra los datasets dorados")
    parser.add_argument("--top-k", type=int, default=5, help="Chunks a recuperar por pregunta")
    parser.add_argument("--out", type=Path, help="Dónde guardar el JSON del resultado")
    parser.add_argument(
        "--dataset",
        help="Ejecuta solo los datasets cuyo paper_id contenga este texto. "
             "Sin esto se recorren todos, incluidos los ~50 de QASPER.",
    )
    parser.add_argument(
        "--include-references",
        action="store_true",
        help="Deja que la bibliografía compita en la recuperación (para comparar A/B)",
    )
    args = parser.parse_args()

    try:
        datasets = load_all_golden_datasets()
    except GoldenDatasetError as error:
        sys.exit(str(error))

    try:
        llm = GroqClient()
    except GroqError as error:
        sys.exit(str(error))

    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    fallos_totales = 0

    if args.dataset:
        datasets = [d for d in datasets if args.dataset in d.paper_id]
        if not datasets:
            sys.exit(f"Ningún dataset dorado con paper_id que contenga {args.dataset!r}.")

    for dataset in datasets:
        if store.count(dataset.paper_id) == 0:
            sys.exit(
                f"El paper '{dataset.paper_id}' del dataset dorado no está ingestado. "
                f"Ingéstalo con: --pdf {dataset.source_pdf} --paper-id {dataset.paper_id}"
            )

        print(f"Ejecutando {len(dataset)} casos sobre '{dataset.paper_id}' (top_k={args.top_k})...")
        try:
            report = run_evaluation(
                dataset, store=store, llm=llm, top_k=args.top_k,
                include_references=args.include_references,
            )
        except GroqError as error:
            sys.exit(str(error))

        print(format_report(report))

        # args.out solo se respeta con un dataset: con varios se pisaría a sí
        # mismo y solo quedaría el último informe.
        un_solo_dataset = len(datasets) == 1
        out = args.out if (args.out and un_solo_dataset) else RESULTS_DIR / f"{dataset.paper_id}-{stamp}.json"
        save_report(report, out)
        print(f"\nResultado guardado en {out}")

        fallos_totales += report.total - report.passed

    sys.exit(1 if fallos_totales else 0)


if __name__ == "__main__":
    main()

from src.ingest.chunker import Chunker
from src.ingest.parser import Page, Paper


def test_chunker_rejects_overlap_equal_or_greater_than_size() -> None:
    try:
        Chunker(chunk_size=100, chunk_overlap=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when chunk_overlap >= chunk_size")


def test_chunker_splits_pages_without_mixing_content() -> None:
    paper = Paper(
        paper_id="paper-1",
        title="Sample",
        page_list=[
            Page(page_number=1, text="one two three four five six seven eight"),
            Page(page_number=2, text="alpha beta gamma delta epsilon zeta eta theta"),
        ],
    )

    chunks = Chunker(chunk_size=20, chunk_overlap=5).split(paper)

    assert [chunk.page for chunk in chunks] == [1, 1, 1, 2, 2, 2]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3, 4, 5]
    assert chunks[0].id == "paper-1::p1::c0"
    assert chunks[3].id == "paper-1::p2::c0"
    assert all(chunk.paper_id == "paper-1" for chunk in chunks)
    assert all(chunk.section is None for chunk in chunks)
    assert "one two" in chunks[0].text
    assert "alpha beta" in chunks[3].text


def test_chunker_respects_overlap_without_cutting_words() -> None:
    chunker = Chunker(chunk_size=16, chunk_overlap=6)

    chunks = chunker._split_text("abc def ghi jkl mno pqr stu vwx")

    assert len(chunks) >= 2
    assert all(len(chunk) <= 16 for chunk in chunks)
    assert all(not chunk.endswith(" ") for chunk in chunks)
    assert chunks[0].split()[-1] == chunks[1].split()[0]


def test_chunker_keeps_single_overlong_word_as_its_own_chunk() -> None:
    chunker = Chunker(chunk_size=5, chunk_overlap=2)
    overlong_word = "supercalifragilisticexpialidocious"

    chunks = chunker._split_text(overlong_word)

    assert chunks == [overlong_word]

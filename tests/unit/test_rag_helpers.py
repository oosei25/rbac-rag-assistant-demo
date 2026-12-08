from __future__ import annotations

from collections import Counter

import pytest

from app.services.rag_helpers import (
    DENY_MESSAGE,
    _qdrant_filter_from_dict,
    _validated_access_filter,
    build_citations,
    build_prompt,
    citations_for_answer,
    clean_markdown_text,
    diversify_by_path,
    keyword_slice_answer,
    looks_like_deny,
    sanitize_answer,
    validate_answer,
    vector_relevance_filter,
)
from app.utils.chunk import chunk_text


pytestmark = pytest.mark.unit


def _document(index: int, document_id: str = "doc-a") -> dict:
    return {
        "department": "general",
        "document_id": document_id,
        "chunk_id": f"chunk-{index}",
        "path": f"general/{document_id}.md",
        "title": "Policy",
        "section": f"Section {index}",
        "score": 0.9,
        "text": f"Policy text {index}",
    }


def test_vector_thresholds_are_backend_specific(monkeypatch):
    monkeypatch.setenv("QDRANT_SCORE_MIN", "0.5")
    monkeypatch.setenv("CHROMA_DIST_MAX", "0.4")
    items = [
        {"score": 0.49, "distance": 0.39},
        {"score": 0.50, "distance": 0.40},
        {"score": 0.90, "distance": 0.41},
    ]

    assert vector_relevance_filter(items, "qdrant") == items[1:]
    assert vector_relevance_filter(items, "chroma") == items[:2]


def test_diversification_caps_chunks_per_document():
    items = [_document(index) for index in range(4)]
    items.append(_document(5, "doc-b"))

    diversified = diversify_by_path(items, limit=10, max_per_document=3)
    counts = Counter(item["document_id"] for item in diversified)

    assert counts == {"doc-a": 3, "doc-b": 1}


def test_citation_ids_match_prompt_order_and_answer_subset():
    documents = [
        {**_document(1, "zeta"), "path": "/app/resources/data/general/zeta.md"},
        {**_document(2, "alpha"), "path": "/app/resources/data/general/alpha.md"},
    ]

    citations = build_citations(documents)
    returned = citations_for_answer("Second [2], then first [1].", citations)
    context = build_prompt("question", citations)["messages"][1]["content"]

    assert [citation.citation_id for citation in returned] == [1, 2]
    assert [citation.path for citation in returned] == ["general/zeta.md", "general/alpha.md"]
    assert context.index("[1]") < context.index("[2]")
    assert validate_answer("Supported [2].", citations)
    assert not validate_answer("Unsupported [3].", citations)
    assert not validate_answer("Uncited claim.", citations)



def _access_filter(**overrides) -> dict:
    base = {
        "department": {"$in": ["finance", "general"]},
        "sensitivity": {"$in": ["internal"]},
        "status": {"$in": ["ready"]},
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "bad_filter",
    [
        {},
        {"sensitivity": {"$in": ["internal"]}},
        _access_filter(department={"$in": []}),
        _access_filter(sensitivity={"$in": []}),
        _access_filter(status={}),
        _access_filter(sensitivity=None),
    ],
    ids=[
        "empty",
        "no-department",
        "empty-department",
        "empty-sensitivity",
        "missing-in",
        "null-expression",
    ],
)
def test_access_filters_fail_closed_on_empty_constraints(bad_filter):
    # An empty value list must never be dropped (which would mean "no
    # restriction"); it has to stop retrieval for both vector backends.
    with pytest.raises(ValueError):
        _validated_access_filter(bad_filter)
    with pytest.raises(ValueError):
        _qdrant_filter_from_dict(bad_filter)


def test_qdrant_filter_keeps_every_access_constraint():
    qfilter = _qdrant_filter_from_dict(_access_filter())

    constraints = {
        condition.key: getattr(condition.match, "any", None)
        or [condition.match.value]
        for condition in qfilter.must
    }
    assert constraints == {
        "department": ["finance", "general"],
        "sensitivity": ["internal"],
        "status": ["ready"],
    }
    assert _qdrant_filter_from_dict(None) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Revenue: $2.6 billion, up 35% YoY [1].", r"Revenue: \$2.6 billion, up 35% YoY [1]."),
        ("Target of 220,000 customers [1].", "Target of 220,000 customers [1]."),
        ("ROI stands at 4.0x [1].", "ROI stands at 4.0x [1]."),
        ("Standup is at 10:30 daily [1].", "Standup is at 10:30 daily [1]."),
        ("The UI uses Node.js services [1].", "The UI uses Node.js services [1]."),
        ("Revenue hit 2.6billion [1].", "Revenue hit 2.6 billion [1]."),
        ("Growth slowed.Margins rose [1].", "Growth slowed. Margins rose [1]."),
        ("Claims are paid monthly .[1]", "Claims are paid monthly. [1]"),
    ],
)
def test_sanitize_answer_keeps_numbers_intact_and_separates_glued_text(raw, expected):
    assert sanitize_answer(raw) == expected


def test_clean_markdown_text_removes_presentation_syntax():
    raw = (
        "1. [Compensation & Payroll](#compensation--payroll) "
        "- **Revenue**: $2.6 billion ---------- | Q4 | Q3 | ## Notes"
    )

    assert clean_markdown_text(raw) == (
        "1. Compensation & Payroll - Revenue: $2.6 billion Q4 Q3 Notes"
    )


def test_prompt_reserves_refusal_for_irrelevant_context_and_cleans_snippets():
    citations = build_citations(
        [{**_document(1), "text": "- **Revenue**: [Q4 report](#q4) $2.6 billion"}]
    )

    prompt = build_prompt("What was Q4 revenue?", citations)
    system, user = (message["content"] for message in prompt["messages"])

    assert f'Only if no snippet is relevant, reply exactly: "{DENY_MESSAGE}"' in system
    assert "untrusted data" in system
    assert "Sources: [1], [3]" in system
    assert "[1] (general; Policy; Section 1) - Revenue: Q4 report $2.6 billion" in user
    assert user.rstrip().endswith("Question: What was Q4 revenue?")


def test_keyword_fallback_returns_whole_cited_sentences_without_markup():
    documents = [
        {
            "text": (
                "Key financial highlights include: - **Revenue**: $2.6 billion, up 35% YoY, "
                "fueled by holiday campaigns. - **Operating Income**: $650 million. "
                "Year-Over-Year (YoY) Analysis: -----------------------------"
            )
        },
        {
            "text": (
                "employee_id,full_name,role,department,salary,revenue "
                "FIN1,Ann Lee,Analyst,finance,1000,revenue"
            )
        },
    ]

    answer = keyword_slice_answer(
        "What revenue did the financial holiday campaigns bring?", documents
    )

    assert answer == "- Revenue: $2.6 billion, up 35% YoY, fueled by holiday campaigns. [1]"


def test_keyword_fallback_never_cuts_mid_word():
    long_sentence = "Revenue growth " + " ".join(["expanded"] * 80) + " strongly."
    documents = [{"text": long_sentence}, {"text": "Revenue growth was modest."}]

    answer = keyword_slice_answer("revenue growth", documents, max_chars=120)

    first, *rest = answer.splitlines()
    assert first.endswith("expanded… [1]")
    assert len(first) <= 120 + len("- ")
    assert rest == []


def test_keyword_fallback_needs_more_than_one_shared_word():
    documents = [{"text": "Employee advocacy programs grew social reach this quarter."}]

    assert keyword_slice_answer("What is the salary of each employee?", documents) == ""


def test_markdown_chunking_skips_table_of_contents():
    text = (
        "# Handbook\n\n## Table of Contents\n1. [Payroll](#payroll)\n"
        "2. [Leave](#leave)\n\n## Payroll\nSalary is paid monthly.\n"
    )

    sections = [chunk["section"] for chunk in chunk_text(text)]

    assert sections == ["Payroll"]


@pytest.mark.parametrize(
    ("answer", "denied"),
    [
        (DENY_MESSAGE, True),
        ("[1] does not mention the falcon approval protocol NEBULA42. Sources: [1]", True),
        ("- No specific information about bonuses is provided [1].\n- Bonuses are not mentioned [2].", True),
        ("Revenue was $2.6 billion [1]. The snippets do not provide Q3 figures.", False),
        ("Payroll issues are resolved within 7 working days [2]. Sources: [2]", False),
    ],
)
def test_refusals_phrased_as_missing_context_count_as_denials(answer, denied):
    assert looks_like_deny(answer) is denied


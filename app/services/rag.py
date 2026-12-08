from __future__ import annotations

import os
import re
from typing import Callable, List, Optional, Tuple

from ollama import Client

from app.policy import (
    allowed_departments,
    allowed_sensitivities,
    infer_requested_departments,
)
from app.schemas import (
    AccessDecisionTrace,
    AppliedAccessFilter,
    CandidateCounts,
    Citation,
)
from app.services.indexer import indexer_service
from app.services.rag_helpers import (
    DENY_MESSAGE,
    build_citations,
    build_prompt,
    chroma_search,
    citations_for_answer,
    cross_encoder_rerank,
    diversify_by_path,
    has_citation_marker,
    keyword_slice_answer,
    lexical_filter,
    lexical_rerank,
    looks_like_deny,
    normalize_hits,
    qdrant_search,
    rewrite_query,
    sanitize_answer,
    validate_answer,
    vector_relevance_filter,
)


class RagBackendError(RuntimeError):
    """Raised when an allowed request cannot reach the generation backend."""


CITATION_REPAIR_REQUEST = (
    "Your answer has no snippet citations. Repeat the same answer, adding the "
    "number of the snippet each fact came from in brackets, like [1], and end "
    "with the line: Sources: [n], [m]"
)


class RagService:
    """Coordinates an authorization-first retrieval and generation flow."""

    def __init__(
        self,
        indexer=indexer_service,
        llm_client=None,
        search_backend: Optional[Callable[[list[float], int, dict], List[dict]]] = None,
        reranker: Optional[Callable[[str, List[dict]], List[dict]]] = None,
    ):
        self.indexer = indexer
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://ollama:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
        self.top_k = int(os.getenv("TOP_K", "6"))
        self.intent_narrowing = os.getenv("INTENT_NARROWING", "1") == "1"
        self.debug = os.getenv("DEBUG_RAG", "0") == "1"
        # Opt-in: the prompt reserves refusals for irrelevant context, so an
        # extractive fallback would mostly override correct refusals.
        self.use_keyword_fallback = os.getenv("USE_KEYWORD_FALLBACK", "0") == "1"
        self.passage_selection = os.getenv("PASSAGE_SELECTION", "0") == "1"
        self.passage_selection_k = int(os.getenv("PASSAGE_SELECTION_K", "5"))
        self.client = llm_client or Client(host=self.ollama_host)
        self.search_backend = search_backend
        self.reranker = reranker or cross_encoder_rerank
        self.deny_msg = DENY_MESSAGE
        self.vector_db = self.indexer.vector_db
        self._passage_instr = (
            "You are a retrieval assistant.\n"
            "Given a question and numbered passages, choose the fewest passages "
            "that directly answer the question.\n"
            "Return only a JSON array of passage numbers, such as [1,3]."
        )

    def _select_passages_llm(self, query_text: str, docs: List[dict]) -> List[dict]:
        if len(docs) <= self.passage_selection_k:
            return docs

        context = "\n\n".join(
            f"[{index}] {(doc.get('text') or '').replace(chr(10), ' ')[:500]}"
            for index, doc in enumerate(docs, 1)
        )
        messages = [
            {"role": "system", "content": self._passage_instr},
            {
                "role": "user",
                "content": (
                    f"Question: {query_text}\n\nPassages:\n{context}\n\n"
                    f"Return up to {self.passage_selection_k} passage numbers."
                ),
            },
        ]

        try:
            response = self.client.chat(
                model=self.ollama_model,
                messages=messages,
                options={"temperature": 0, "num_predict": 60},
            )
            raw = (response.get("message", {}) or {}).get("content", "")
        except Exception as exc:
            if self.debug:
                print("[rag] passage selection failed:", exc)
            return docs[: self.passage_selection_k]

        selected_ids = {
            int(match)
            for match in re.findall(r"\d+", raw)
            if 1 <= int(match) <= len(docs)
        }
        # The selector may choose passages, but it cannot reorder retrieval.
        selected = [
            doc for index, doc in enumerate(docs, 1) if index in selected_ids
        ][: self.passage_selection_k]
        return selected or docs[: self.passage_selection_k]

    def _repair_citations(self, prompt: dict, raw_answer: str) -> Optional[str]:
        """Ask once for citations on an answer that has none.

        Small local models sometimes drop citation markers from an otherwise
        grounded answer. The uncited text is never returned: only a repaired
        answer is, and it must still pass validate_answer like any other.
        """
        messages = [
            *prompt["messages"],
            {"role": "assistant", "content": raw_answer},
            {"role": "user", "content": CITATION_REPAIR_REQUEST},
        ]
        try:
            response = self.client.chat(
                model=self.ollama_model,
                messages=messages,
                options=prompt["options"],
            )
        except Exception as exc:
            if self.debug:
                print("[rag] citation repair failed:", exc)
            return None
        repaired = sanitize_answer(
            ((response.get("message", {}) or {}).get("content", "") or "").strip()
        )
        if not repaired or looks_like_deny(repaired):
            return None
        return repaired

    def _search_backend(self, vector, k: int, filt: dict):
        if self.search_backend is not None:
            return self.search_backend(vector, k, filt)
        if self.vector_db == "qdrant":
            return qdrant_search(vector, k, filt)
        return chroma_search(vector, k, filt)

    @staticmethod
    def _access_filter(departments: set[str], sensitivities: set[str]) -> dict:
        return {
            "department": {"$in": sorted(departments)},
            "sensitivity": {"$in": sorted(sensitivities)},
            "status": {"$in": ["ready"]},
        }

    def retrieve_with_trace(
        self, query_text: str, role: str, k: Optional[int] = None
    ) -> Tuple[List[dict], dict]:
        k = k or self.top_k
        allowed = set(allowed_departments(role))
        allowed_sensitivity = set(allowed_sensitivities(role))
        requested = infer_requested_departments(query_text)
        diagnostics = {
            "allowed_departments": sorted(allowed),
            "requested_departments": sorted(requested),
            "initial_filter_departments": sorted(allowed),
            "fallback_filter_departments": [],
            "authorized_after_policy": 0,
            "authorized_after_relevance": 0,
            "selected_for_generation": 0,
        }

        # This check precedes embedding and vector search. An unknown role can
        # never turn an empty filter into an unfiltered backend request.
        if not allowed or not allowed_sensitivity:
            return [], diagnostics

        retrieval_departments = allowed
        if self.intent_narrowing:
            requested_allowed = requested & allowed
            if requested != {"general"} and requested_allowed:
                retrieval_departments = requested_allowed
        diagnostics["initial_filter_departments"] = sorted(retrieval_departments)

        vector = self.indexer.embed_one(rewrite_query(query_text))
        fetch_k = max(k * 4, 12)
        hits = list(
            self._search_backend(
                vector,
                fetch_k,
                self._access_filter(retrieval_departments, allowed_sensitivity),
            )
        )
        if retrieval_departments != allowed:
            # Intent changes priority, not eligibility. A broad authorized
            # search prevents an imperfect classifier from causing denial.
            hits.extend(
                self._search_backend(
                    vector,
                    fetch_k,
                    self._access_filter(allowed, allowed_sensitivity),
                )
            )
            diagnostics["fallback_filter_departments"] = sorted(allowed)
        candidates = normalize_hits(hits)
        candidates = vector_relevance_filter(candidates, self.vector_db)

        # Defense in depth: reject backend results outside the authenticated
        # policy even if a vector backend ignores or misapplies its filter.
        candidates = [
            item
            for item in candidates
            if item.get("department") in allowed
            and item.get("sensitivity", "internal") in allowed_sensitivity
            and item.get("status", "ready") == "ready"
        ]
        diagnostics["authorized_after_policy"] = len(candidates)
        candidates = lexical_filter(query_text, candidates)
        diagnostics["authorized_after_relevance"] = len(candidates)
        candidates = diversify_by_path(candidates, limit=fetch_k)
        candidates = lexical_rerank(query_text, candidates, boost=0.25)
        candidates = self.reranker(query_text, candidates)
        selected = candidates[:k]
        diagnostics["selected_for_generation"] = len(selected)
        return selected, diagnostics

    def retrieve(
        self, query_text: str, role: str, k: Optional[int] = None
    ) -> List[dict]:
        documents, _diagnostics = self.retrieve_with_trace(query_text, role, k)
        return documents

    def generate_from_documents_with_reason(
        self, query_text: str, docs: List[dict]
    ) -> Tuple[str, List[Citation], str]:
        if not docs:
            return self.deny_msg, [], "no_authorized_relevant_context"
        if self.passage_selection:
            docs = self._select_passages_llm(query_text, docs)

        citations = build_citations(docs)
        prompt = build_prompt(query_text, citations)
        try:
            response = self.client.chat(
                model=self.ollama_model,
                messages=prompt["messages"],
                options=prompt["options"],
            )
            raw_answer = (response.get("message", {}) or {}).get("content", "").strip()
        except Exception as exc:
            if self.debug:
                print("[rag] generation failed:", exc)
            raise RagBackendError("Model backend unavailable") from exc

        answer = sanitize_answer(raw_answer)
        if looks_like_deny(answer):
            if self.use_keyword_fallback:
                fallback = keyword_slice_answer(query_text, docs)
                if fallback:
                    answer = sanitize_answer(fallback)
                else:
                    return self.deny_msg, [], "model_returned_no_grounded_answer"
            else:
                return self.deny_msg, [], "model_returned_no_grounded_answer"

        if not has_citation_marker(answer):
            # Unknown citation IDs are not repaired: they signal fabrication.
            answer = self._repair_citations(prompt, raw_answer) or answer

        if not validate_answer(answer, citations):
            return self.deny_msg, [], "answer_failed_citation_validation"
        return (
            answer,
            citations_for_answer(answer, citations),
            "grounded_authorized_answer",
        )

    def generate_from_documents(
        self, query_text: str, docs: List[dict]
    ) -> Tuple[str, List[Citation]]:
        answer, citations, _reason = self.generate_from_documents_with_reason(
            query_text, docs
        )
        return answer, citations

    @staticmethod
    def build_access_trace(
        role: str,
        diagnostics: dict,
        reason: str,
        citations: List[Citation],
    ) -> AccessDecisionTrace:
        if not diagnostics["allowed_departments"]:
            reason = "role_not_authorized"
        decision = "answered" if reason == "grounded_authorized_answer" else "denied"
        return AccessDecisionTrace(
            authenticated_role=role,
            allowed_departments=diagnostics["allowed_departments"],
            requested_departments=diagnostics["requested_departments"],
            applied_filter=AppliedAccessFilter(
                initial_departments=diagnostics["initial_filter_departments"],
                fallback_departments=diagnostics["fallback_filter_departments"],
            ),
            candidate_counts=CandidateCounts(
                authorized_after_policy=diagnostics["authorized_after_policy"],
                authorized_after_relevance=diagnostics["authorized_after_relevance"],
                selected_for_generation=diagnostics["selected_for_generation"],
            ),
            decision=decision,
            reason=reason,
            authorized_source_count=len(citations),
        )

    def generate_with_trace(
        self, query_text: str, role: str
    ) -> Tuple[str, List[Citation], AccessDecisionTrace]:
        documents, diagnostics = self.retrieve_with_trace(query_text, role)
        answer, citations, reason = self.generate_from_documents_with_reason(
            query_text, documents
        )
        trace = self.build_access_trace(role, diagnostics, reason, citations)
        return answer, citations, trace

    def generate(self, query_text: str, role: str) -> Tuple[str, List[Citation]]:
        answer, citations, _trace = self.generate_with_trace(query_text, role)
        return answer, citations


rag_service = RagService()


def retrieve(query_text: str, role: str, k: Optional[int] = None) -> List[dict]:
    return rag_service.retrieve(query_text, role, k)


def generate(query_text: str, role: str) -> Tuple[str, List[Citation]]:
    return rag_service.generate(query_text, role)


def generate_with_trace(
    query_text: str, role: str
) -> Tuple[str, List[Citation], AccessDecisionTrace]:
    return rag_service.generate_with_trace(query_text, role)


__all__ = [
    "RagBackendError",
    "RagService",
    "generate",
    "generate_with_trace",
    "rag_service",
    "retrieve",
]

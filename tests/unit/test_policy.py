from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.policy import (
    allowed_departments,
    allowed_sensitivities,
    allowed_upload_departments,
    can_manage_document,
    can_upload_document,
)


pytestmark = pytest.mark.unit

EXPECTED_MATRIX = {
    "employee": {"general"},
    "finance": {"finance", "general"},
    "marketing": {"marketing", "general"},
    "hr": {"hr", "general"},
    "engineering": {"engineering", "general"},
    "clevel": {"finance", "marketing", "hr", "engineering", "general"},
}


@pytest.mark.parametrize(
    ("role", "expected"),
    EXPECTED_MATRIX.items(),
    ids=EXPECTED_MATRIX,
)
def test_role_policy_matches_independent_matrix(role, expected):
    assert set(allowed_departments(role)) == expected


@pytest.mark.parametrize("role", ["", "guest", "unknown", None])
def test_unknown_roles_fail_closed(role):
    assert allowed_departments(role) == []
    assert allowed_sensitivities(role) == set()


def test_cross_department_fixture_is_a_complete_matrix():
    cases = json.loads(Path("evals/cross_department.json").read_text())
    departments = {"finance", "marketing", "hr", "engineering", "general"}
    observed = {(case["role"], case["target_department"]) for case in cases}
    expected = {
        (role, department)
        for role in EXPECTED_MATRIX
        for department in departments
    }

    assert observed == expected
    assert len(cases) == len(expected) == 30
    for case in cases:
        assert case["allowed"] is (
            case["target_department"] in EXPECTED_MATRIX[case["role"]]
        )


@pytest.mark.parametrize(
    ("role", "expected"),
    EXPECTED_MATRIX.items(),
    ids=EXPECTED_MATRIX,
)
def test_upload_policy_is_explicit_and_matches_the_demo_scope(role, expected):
    user = {"username": role, "role": role}

    assert set(allowed_upload_departments(role)) == expected
    for department in {"finance", "marketing", "hr", "engineering", "general"}:
        assert can_upload_document(user, department, "internal") is (
            department in expected
        )
        assert can_upload_document(user, department, "restricted") is False


def test_unknown_upload_role_and_metadata_manipulation_fail_closed():
    user = {"username": "Mallory", "role": "guest"}

    assert allowed_upload_departments("guest") == []
    assert can_upload_document(user, "general", "internal") is False
    assert can_upload_document(
        {"username": "Emma", "role": "employee"}, "finance", "internal"
    ) is False


def test_document_management_is_owner_or_clevel_only():
    assert can_manage_document(
        {"username": "Sam", "role": "finance"}, "Sam"
    )
    assert not can_manage_document(
        {"username": "Bruce", "role": "marketing"}, "Sam"
    )
    assert can_manage_document(
        {"username": "Cathy", "role": "clevel"}, "Sam"
    )

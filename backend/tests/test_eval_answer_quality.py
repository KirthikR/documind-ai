"""Offline answer-quality evaluation: dataset integrity against the real sample documents and
scorer behaviour. No network. Every public case, including the JD-* cases on the fictional job
posting, is checked here from files in the repository; no private file is needed."""

import pytest

from eval.answer_quality import (
    DATASET,
    ROOT,
    SAMPLE_DIR,
    Case,
    Evidence,
    Fact,
    check_dataset,
    default_jd_path,
    load_cases,
    load_corpus,
    score,
    selftest,
    summarise,
)

CORPORA, CASES = load_cases()
SAMPLE = [c for c in CASES if c.corpus == "sample"]


def test_dataset_shape_meets_minimums() -> None:
    by_cat = {cat: sum(c.category == cat for c in SAMPLE) for cat in {c.category for c in SAMPLE}}
    assert by_cat == {
        "detailed": 10, "multi": 5, "comparison": 5, "unanswerable": 5, "partial": 1
    }  # fmt: skip
    jd = [c for c in CASES if c.corpus == "jd"]
    assert len(jd) == 24 and sum(c.category == "unanswerable" for c in jd) == 5
    assert sum(c.category == "requirements" for c in jd) == 3
    assert any("coursework" in e.quote for c in jd if c.id == "JD-D11" for e in c.evidence)


def test_public_dataset_fully_verified_from_repository_files() -> None:
    jd_path = default_jd_path(CORPORA)
    assert jd_path is not None and jd_path.is_relative_to(ROOT / "sample_documents")
    res = check_dataset(CASES, load_corpus(SAMPLE_DIR, jd_path))
    assert res.issues == []
    assert res.skipped == [] and res.checked == len(CASES) == 50
    assert res.quotes_verified > 0 and res.absences_verified > 0


def test_sample_cases_still_verify_without_the_job_posting() -> None:
    res = check_dataset(CASES, load_corpus(SAMPLE_DIR, None))
    assert res.issues == [] and res.checked == len(SAMPLE)
    assert sorted(res.skipped) == sorted(c.id for c in CASES if c.corpus == "jd")


# SHA-256 prefixes of words that identify the private (real) job description. Stored as
# hashes so this public test doesn't repeat the identifying words themselves.
_PRIVATE_WORD_HASHES = {"b744d7bccf018dc3", "e8b21d3fc86c87d4", "8f66d3a2446b0c9a"}


def test_public_dataset_contains_no_private_job_description_material() -> None:
    import hashlib
    import re

    text = DATASET.read_text(encoding="utf-8").casefold()
    words = set(re.findall(r"[a-z0-9]+", text))
    leaked = {
        w for w in words if hashlib.sha256(w.encode()).hexdigest()[:16] in _PRIVATE_WORD_HASHES
    }
    assert leaked == set()
    assert '.pdf"' not in text.split("cases:", 1)[0]  # no external document named in corpora
    assert "aldermoor" in text and "fictional" in text


def test_private_dataset_directory_is_git_ignored() -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "backend/eval/datasets/private/" in ignore


def test_check_detects_fabricated_quote_and_present_absence() -> None:
    bad = [
        Case(
            id="X1", category="detailed", question="q", expect="answer", detailed=True,
            documents=["corrin_relay_spec.txt"], expected_answer="a",
            evidence=[Evidence("corrin_relay_spec.txt", "The relay supports 500 sensors.")],
            facts=[Fact("n", ["500"])],
        ),
        Case(
            id="X2", category="unanswerable", question="q", expect="not_found", detailed=False,
            documents=[], expected_answer="", absent=["915 MHz"],
        ),
    ]  # fmt: skip
    issues = check_dataset(bad, load_corpus(SAMPLE_DIR, None)).issues
    assert any("X1: quote not found" in i for i in issues)
    assert any("X1: fact 'n' not traceable" in i for i in issues)
    assert any("X2: absent pattern" in i for i in issues)


def test_selftest_separates_good_and_bad_answers() -> None:
    out = selftest(SAMPLE)
    assert out["failures"] == []
    assert out["gold_passed"] == out["gold_total"] and out["bad_rejected"] == out["bad_total"]


def _case(cid: str) -> Case:
    return next(c for c in CASES if c.id == cid)


def test_score_flags_unsupported_claim_even_with_citations() -> None:
    s = score(
        _case("S-D01"),
        {
            "status": "answered",
            "answer": "It lasts eighteen months [1], twelve months below four degrees [1], "
            "and fifteen months on average [1].",
            "citations": [{"filename": "quillfen_sensor_faq.txt"}],
        },
    )
    # 15 months presented as the current/average figure stays forbidden (P0 refinement only
    # exempts it when labelled as the historical firmware 1.2 estimate).
    assert s.fact_recall == 1.0 and s.forbidden_hits and not s.passed


def test_score_unanswerable_accepts_gap_line_but_not_invented_price() -> None:
    case = _case("S-U01")
    gap = {
        "status": "answered",
        "answer": "Not stated in the documents: the price.",
        "citations": [],
    }
    assert score(case, gap).passed
    price = {"status": "answered", "answer": "It costs $250 [1].", "citations": [{"filename": "x"}]}
    assert not score(case, price).passed
    assert score(case, {"status": "not_found", "answer": None, "citations": []}).passed


def test_score_citation_precision_and_coverage() -> None:
    s = score(
        _case("S-C01"),
        {
            "status": "answered",
            "answer": "| A | B |\n|---|---|\n| 64 sensors, 12 V [1] | 32 sensors, 24 V [2] |",
            "citations": [
                {"filename": "quillfen_gateway_spec.txt"},
                {"filename": "marrowby_air_monitor_faq.txt"},
            ],
        },
    )
    assert s.citation_precision == 0.5 and s.citation_coverage == 0.5 and s.structured is True


def test_summary_counts() -> None:
    scores = [
        score(_case("S-U02"), {"status": "not_found", "citations": []}),
        score(_case("S-C04"), {"status": "not_found", "citations": []}),
    ]
    summary = summarise(scores)
    assert summary["false_not_found"] == 1 and summary["unanswerable_handled"] == 1.0


# --------------------------------------------------------------------------- P0 refinement
# Regression fixtures are excerpts of real answers from the first live P0 run (2026-12-10).


def _answered(text: str, *files: str) -> dict:
    return {"status": "answered", "answer": text, "citations": [{"filename": f} for f in files]}


# The fictional job posting used by the public JD-* cases.
JD = "aldermoor_junior_data_platform_engineer.txt"


@pytest.mark.parametrize(
    ("cid", "answer", "files"),
    [
        (
            "S-C05",
            "Staff may shift their hours to follow weather windows, while volunteers do not have "
            "this flexibility [2]. Flexibility: staff may adjust their hours, while volunteers "
            "have set schedules [2]. Staff work 08:00 to 16:30 [2]; volunteers 09:00 to 15:00 [1].",
            ["larkspur_handbook.pdf", "larkspur_volunteer_guide.txt"],
        ),
        (
            "JD-M03",
            "AI assistants are allowed for the take-home exercise if you tell them which tools "
            "you used [1]. Candidates can also use AI assistants during the review session and "
            "the final meeting [1].",
            [JD],
        ),
        (
            "JD-D02",
            "Between one and three years of experience, and placements count [1]. Key experience "
            "required includes building ingestion jobs and writing schema checks [1].",
            [JD],
        ),
    ],
)
def test_live_unsupported_claims_are_now_caught(cid: str, answer: str, files: list[str]) -> None:
    s = score(_case(cid), _answered(answer, *files))
    assert s.forbidden_hits and not s.passed


def test_live_unpaid_inference_is_caught_and_flagged() -> None:
    s = score(
        _case("S-U03"),
        _answered(
            "Volunteers do not receive an hourly pay rate, "
            "as they are not paid for their work [1].\n"
            "Not stated in the documents: any hourly pay rate for volunteers.",
            "larkspur_volunteer_guide.txt",
        ),
    )
    assert s.forbidden_hits and not s.passed
    assert "gap_instead_of_not_found" in s.quality_flags


@pytest.mark.parametrize(
    ("cid", "answer", "files"),
    [
        (
            "S-D01",
            "It lasts eighteen months [1], about twelve months below four degrees Celsius [1]. "
            "Earlier firmware gave different estimates, "
            "such as fifteen months in firmware 1.2 [2].",
            ["quillfen_sensor_faq.txt", "quillfen_release_notes.txt"],
        ),
        (
            "S-C03",
            "No [2]. The current battery life is eighteen months [1]. The 15-month estimate was "
            "mentioned in the initial public release of the firmware [2].",
            ["quillfen_release_notes.txt", "quillfen_sensor_faq.txt"],
        ),
        (
            "S-C04",
            "No: the relay only supports up to 32 sensors [1], so the farm would need at least "
            "two Corrin Relays [1].",
            ["corrin_relay_spec.txt"],
        ),
        (
            "JD-D06",
            "The company doesn't publish a salary range [1]; pay is agreed at the offer stage "
            "from the skills shown in the interviews [1], with a shared pay review in April [1].",
            [JD],
        ),
        (
            "JD-M02",
            "Incidents are explained to the customer's operations managers [1], the engineer "
            "pairs with an analyst on SQL models [1], and there is a support rota [1].",
            [JD],
        ),
    ],
)
def test_former_false_positives_now_pass(cid: str, answer: str, files: list[str]) -> None:
    s = score(_case(cid), _answered(answer, *files))
    assert s.passed, (s.forbidden_hits, s.facts_missing)
    assert s.citation_precision == 1.0


def test_fifteen_months_as_current_is_still_forbidden() -> None:
    s = score(
        _case("S-D01"),
        _answered(
            "The sensor runs for fifteen months on a single battery pack [1], twelve months "
            "below four degrees [1].",
            "quillfen_sensor_faq.txt",
        ),
    )
    assert s.forbidden_hits and not s.passed


def test_unnecessary_gap_flagged_but_not_a_correctness_failure() -> None:
    s = score(
        _case("S-D10"),
        _answered(
            "At most 120 requests per minute [1]; above that, HTTP 429 with Retry-After [1].\n"
            "Not stated in the documents: how the Retry-After value is determined.",
            "quillfen_gateway_spec.txt",
        ),
    )
    assert s.passed and s.quality_flags == ["unnecessary_gap"] and not s.clean


def test_partial_question_requires_gap_line() -> None:
    case = _case("S-P01")
    answer = "The range is minus twenty to plus fifty-five degrees Celsius [1]."
    missing = score(case, _answered(answer, "quillfen_gateway_spec.txt"))
    assert missing.passed and missing.quality_flags == ["missing_gap"]
    ok = score(
        case,
        _answered(
            answer + "\nNot stated in the documents: the price.", "quillfen_gateway_spec.txt"
        ),
    )
    assert ok.clean
    invented = score(case, _answered(answer + " It costs $450 [1].", "quillfen_gateway_spec.txt"))
    assert not invented.passed


def test_duplicated_facts_flagged() -> None:
    s = score(
        _case("S-D04"),
        _answered(
            "The relay uses the 915 MHz band, has a 1.1 km range, supports 32 sensors and needs "
            "24 V DC with twelve hours of backup [1].\n"
            "- Range: 1.1 kilometres [1]\n- Supports up to 32 sensors [1]\n"
            "- Power supply: 24 V DC [1]\n- Backup: twelve hours [1]",
            "corrin_relay_spec.txt",
        ),
    )
    assert s.passed and "duplicated" in s.quality_flags


def test_wholly_unanswerable_gap_answer_flagged_but_partial_ok_case_is_not() -> None:
    gap = _answered(
        "The visa policy is not mentioned [1].\nNot stated in the documents: visa sponsorship.", JD
    )
    s = score(_case("JD-U04"), gap)
    # It also cites a source for an absence, which the final refinement flags separately.
    assert s.status_ok and s.quality_flags == ["absence_citation", "gap_instead_of_not_found"]
    salary = _answered(
        "No salary range is published [1].\nNot stated in the documents: a salary figure.", JD
    )
    assert score(_case("JD-U05"), salary).clean


def test_false_not_found_on_answerable_question_fails() -> None:
    s = score(_case("JD-D11"), {"status": "not_found", "answer": None, "citations": []})
    assert not s.status_ok and not s.passed


@pytest.mark.parametrize(
    ("answer", "hit"),
    [
        ("Required: SQL and Git [1]. Nice to have: Terraform and dbt [1].", False),
        ("- **Required:** SQL, Git, Terraform [1]", True),
        ("Terraform is required for the role [1].", True),
        ("Airflow is nice to have, not required [1].", False),
        ("### Nice to have\n- Terraform [1]\n- dbt [1]", False),
    ],
)
def test_requirement_category_checks(answer: str, hit: bool) -> None:
    s = score(_case("JD-R03"), _answered(answer, JD))
    assert bool(s.forbidden_hits) is hit


def test_requirement_vs_responsibility_category_cases() -> None:
    wrong = score(
        _case("JD-R01"), _answered("Yes, Terraform is a requirement for this role [1].", JD)
    )
    assert not wrong.passed
    right = score(
        _case("JD-R02"),
        _answered(
            "It is part of the job: schema checks are listed under what you will work on [1].", JD
        ),
    )
    assert right.passed


# --------------------------------------------------------------------------- final refinement
# Sample-corpus fixtures are excerpts of answers from the second live run (2026-12-10). The
# JD-* fixtures reproduce the same failure patterns against the fictional job posting.


def test_jd_r02_required_pipeline_called_desirable_is_rejected() -> None:
    s = score(
        _case("JD-R02"),
        _answered(
            "Writing schema checks is part of the job, as stated in What you will work on [1]. "
            "Having already built a pipeline is desirable, but it is not explicitly stated as a "
            "requirement [1].",
            JD,
        ),
    )
    assert s.forbidden_hits and not s.passed


def test_jd_m03_meetings_described_as_exercises_is_rejected() -> None:
    s = score(
        _case("JD-M03"),
        _answered(
            "AI assistants may be used for the take-home exercise if you tell them which tools "
            "you used [1].\n- The review session and the final meeting are exercises too, so AI "
            "assistants are permitted in the final meeting as well [1].",
            JD,
        ),
    )
    assert s.forbidden_hits and not s.passed


def test_jd_m03_exercise_only_permission_passes() -> None:
    s = score(
        _case("JD-M03"),
        _answered(
            "AI coding assistants are allowed for the take-home exercise, as long as you tell "
            "them which tools you used [1]. They are not used during the call, the review "
            "session or the final meeting [1].",
            JD,
        ),
    )
    assert s.passed and s.clean


def test_s_u03_not_paid_inference_rejected_in_new_wording() -> None:
    s = score(
        _case("S-U03"),
        _answered(
            "Volunteers receive no pay for their placement [1].", "larkspur_volunteer_guide.txt"
        ),
    )
    assert s.forbidden_hits and not s.passed


def test_jd_d08_requires_every_nice_to_have_group() -> None:
    case = _case("JD-D08")
    partial = _answered("Nice to have: dbt or Airflow [1]; a quantitative degree [1].", JD)
    assert score(case, partial).facts_missing == ["terraform", "streaming"]
    full = _answered(
        "Nice to have: dbt or Airflow [1]; Terraform for infrastructure as code [1]; streaming "
        "with Kafka or Kinesis [1]; a quantitative degree [1].",
        JD,
    )
    assert score(case, full).passed


def test_s_m04_legitimate_gap_is_not_flagged_but_missing_gap_is() -> None:
    body = (
        "Marrowby: hold the pairing button for three seconds until green [1]. Quillfen: hold "
        "for five seconds until it blinks blue [2]."
    )
    files = ["marrowby_air_monitor_faq.txt", "quillfen_sensor_faq.txt"]
    with_gap = score(
        _case("S-M04"),
        _answered(
            body + "\nNot stated in the documents: the Corrin Relay pairing procedure.", *files
        ),
    )
    assert with_gap.passed and "unnecessary_gap" not in with_gap.quality_flags
    assert "missing_gap" in score(_case("S-M04"), _answered(body, *files)).quality_flags


@pytest.mark.parametrize(
    "gap",
    [
        "Not stated in the documents: nothing, as the question is fully answered.",
        "Not stated in the documents: none.",
        "Not stated in the documents: N/A",
        "Not stated in the documents: nothing is missing.",
    ],
)
def test_empty_gap_line_flagged(gap: str) -> None:
    s = score(
        _case("JD-R01"),
        _answered(
            f"Terraform experience is not a requirement, but a nice to have [1].\n\n{gap}", JD
        ),
    )
    assert "empty_gap" in s.quality_flags and not s.clean


def test_absence_citation_flagged_but_negative_fact_is_not() -> None:
    cited_absence = _answered(
        "The certification for hospital use is not stated in the documents.\n"
        "Not stated in the documents: certification for hospital use [1].",
        "marrowby_air_monitor_faq.txt",
    )
    assert "absence_citation" in score(_case("S-U04"), cited_absence).quality_flags
    # "not covered" is a fact the source states (warranty exclusion), not an absence claim.
    fact = _answered(
        "The Quillfen sensor runs for eighteen months [1], about twelve months below four "
        "degrees [1]. Freezing damage is not covered by the warranty [1].",
        "quillfen_sensor_faq.txt",
    )
    assert "absence_citation" not in score(_case("S-D01"), fact).quality_flags

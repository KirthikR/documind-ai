"""Answer-quality evaluation (P0): dataset verification, scoring and an opt-in live runner.

    python -m eval.answer_quality --check                  # offline: dataset vs documents
    python -m eval.answer_quality --selftest               # offline: scorer sanity check
    python -m eval.answer_quality --live --max-calls 50 --max-neurons 9000
                                                           # LIVE: costs Neurons

Everything needed is in the repository: the ``sample`` corpus (sample_documents/) and the
``jd`` corpus, a fictional job posting under sample_documents/job_posting/. A different
posting can be evaluated with ``--dataset PATH --jd FILE``; such private datasets belong in
eval/datasets/private/, which is git-ignored and never published.

Offline modes make no network calls and produce no quality figures. ``--check`` proves every
expected fact is traceable to a verbatim quote in the actual document text (extracted by the
application's own code) and that every unanswerable question really is absent from its corpus.
``--selftest`` proves the scorer separates correct answers from wrong ones; its numbers
measure the scorer, not DocuMind.

``--live`` sends each question to ``POST /api/chat`` of an already-running backend, scoped to
the case's corpus. It never uploads, re-ingests or deletes documents: if a corpus document is
not already ready in the backend, it stops before any chat call. It stops before a call that
could cross ``--max-calls`` or once reported Neurons reach ``--max-neurons``.

Automatic metrics are lexical: they cannot judge faithfulness of paraphrase. The report
leaves a human rubric column (1-5 usefulness/structure, unsupported-claim yes/no) blank.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from app.ingestion.extract import PDF, TXT, extract

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(__file__).with_name("datasets") / "answers_v1.yaml"
SAMPLE_DIR = ROOT / "sample_documents"
REPORTS = Path(__file__).with_name("reports")
GAP_LINE = re.compile(r"not stated in the documents", re.IGNORECASE)
STRUCTURE = re.compile(r"^\s*(?:[-*•]\s|\d+[.)]\s|#{1,6}\s|\|)", re.MULTILINE)
EMPTY_GAP = re.compile(
    r"not stated in the documents:?\s*(?:\[[\d,\s]+\]\s*)?"
    r"(?:nothing|none|n/?a|no(?:thing)?(?: information)? (?:is )?missing|[^\n]*fully answered)",
    re.IGNORECASE,
)
ABSENCE = re.compile(
    r"\b(?:not|never) (?:stated|mentioned|specified|described)\b"
    r"|\bnot stated in the documents\b|\bdoes not (?:say|mention|specify|state)\b",
    re.IGNORECASE,
)
MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


@dataclass(frozen=True)
class Evidence:
    document: str
    quote: str
    page: int | None = None


@dataclass(frozen=True)
class Fact:
    name: str
    any_of: list[str]
    inferred: bool = False  # reasoned conclusion: exempt from quote tracing


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    expect: str  # "answer" | "not_found"
    detailed: bool
    documents: list[str]
    expected_answer: str
    corpus: str = "sample"
    evidence: list[Evidence] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    not_found_when: str = ""
    # Citations to these documents are legitimate but not required (citation precision only).
    allowed_documents: list[str] = field(default_factory=list)
    # answer cases: part of the question is genuinely unanswerable, so a gap line is REQUIRED.
    partial: bool = False
    # not_found cases: a supported partial answer plus a gap line is acceptable (not flagged).
    partial_answer_ok: bool = False


def default_jd_path(corpora_spec: dict[str, str]) -> Path | None:
    """The in-repository job posting named by the dataset, or None if it isn't a repo file
    (e.g. a private dataset that names an external document)."""
    spec = corpora_spec.get("jd")
    if not spec:
        return None
    path = ROOT / spec
    return path if path.is_file() else None


def load_cases(path: Path = DATASET) -> tuple[dict[str, str], list[Case]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for c in raw["cases"]:
        c = dict(c)
        c["evidence"] = [Evidence(**e) for e in c.get("evidence", [])]
        c["facts"] = [Fact(**f) for f in c.get("facts", [])]
        cases.append(Case(**c))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return raw["corpora"], cases


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_corpus(
    sample_dir: Path, jd_path: Path | None
) -> dict[str, dict[str, dict[int | None, str]]]:
    """corpus name -> filename -> page (None for TXT) -> whitespace-collapsed text."""

    def read(path: Path) -> dict[int | None, str]:
        kind = PDF if path.suffix.lower() == ".pdf" else TXT
        doc = extract(path, kind, max_pdf_pages=300)
        return {p.page: _collapse(p.text) for p in doc.pages}

    corpora: dict[str, dict[str, dict[int | None, str]]] = {
        "sample": {
            p.name: read(p) for p in sorted(sample_dir.iterdir()) if p.suffix in {".txt", ".pdf"}
        }
    }
    if jd_path is not None:
        corpora["jd"] = {jd_path.name: read(jd_path)}
    return corpora


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


# --------------------------------------------------------------------------- offline check


@dataclass
class CheckResult:
    checked: int = 0
    skipped: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    quotes_verified: int = 0
    facts_traced: int = 0
    absences_verified: int = 0


def check_dataset(
    cases: list[Case], corpora: dict[str, dict[str, dict[int | None, str]]]
) -> CheckResult:
    res = CheckResult()
    for case in cases:
        if case.corpus not in corpora:
            res.skipped.append(case.id)
            continue
        res.checked += 1
        docs = corpora[case.corpus]
        if case.expect not in {"answer", "not_found"}:
            res.issues.append(f"{case.id}: unknown expect {case.expect!r}")
        for name in [*case.documents, *case.allowed_documents]:
            if name not in docs:
                res.issues.append(f"{case.id}: document {name!r} not in corpus {case.corpus!r}")
        if case.partial and case.expect != "answer":
            res.issues.append(f"{case.id}: partial applies to answer cases only")
        if case.partial and not case.absent:
            res.issues.append(f"{case.id}: partial case needs absent patterns for the missing part")
        if case.partial_answer_ok and case.expect != "not_found":
            res.issues.append(f"{case.id}: partial_answer_ok applies to not_found cases only")
        quotes: list[str] = []
        for ev in case.evidence:
            pages = docs.get(ev.document)
            if pages is None:
                res.issues.append(f"{case.id}: evidence document {ev.document!r} missing")
                continue
            if ev.document not in case.documents:
                res.issues.append(f"{case.id}: evidence document {ev.document!r} not in documents")
            quote = _collapse(ev.quote)
            where = [pages[ev.page]] if ev.page is not None and ev.page in pages else pages.values()
            if ev.page is not None and ev.page not in pages:
                res.issues.append(f"{case.id}: page {ev.page} not in {ev.document!r}")
            elif any(quote in text for text in where):
                res.quotes_verified += 1
                quotes.append(quote)
            else:
                res.issues.append(
                    f"{case.id}: quote not found verbatim in {ev.document!r}: {quote[:60]!r}"
                )
        for fact in case.facts:
            if fact.inferred:
                continue
            if any(_search(p, q) for p in fact.any_of for q in quotes):
                res.facts_traced += 1
            else:
                res.issues.append(
                    f"{case.id}: fact {fact.name!r} not traceable to any evidence quote"
                )
        if case.absent:
            everything = " ".join(t for pages in docs.values() for t in pages.values())
            for pattern in case.absent:
                if _search(pattern, everything):
                    res.issues.append(f"{case.id}: absent pattern {pattern!r} occurs in the corpus")
                else:
                    res.absences_verified += 1
        if case.expect == "not_found":
            if case.documents or case.evidence or case.facts:
                res.issues.append(
                    f"{case.id}: not_found case must not list documents/evidence/facts"
                )
            if not case.absent:
                res.issues.append(f"{case.id}: not_found case needs absent patterns")
        elif not case.evidence or not case.facts:
            res.issues.append(f"{case.id}: answer case needs evidence and facts")
    return res


# --------------------------------------------------------------------------- scoring


@dataclass
class CaseScore:
    id: str
    category: str
    status: str
    status_ok: bool
    fact_recall: float | None
    facts_missing: list[str]
    forbidden_hits: list[str]
    citation_precision: float | None
    citation_coverage: float | None
    structured: bool | None
    gap_line: bool
    words: int
    truncated: bool
    passed: bool
    # Answer-quality flags, kept separate from correctness (``passed``):
    #   unnecessary_gap        gap line on a fully answerable question
    #   missing_gap            partial question answered without naming the missing part
    #   duplicated             two or more required facts each stated in two or more places
    #   gap_instead_of_not_found  wholly unanswerable question answered instead of NOT_FOUND
    #   empty_gap              a gap line that says nothing is missing ("Not stated: nothing")
    #   absence_citation       a citation attached to a statement that something is NOT stated
    quality_flags: list[str] = field(default_factory=list)
    clean: bool = False
    neurons: float | None = None
    human_usefulness_1_5: None = None
    human_unsupported_claim: None = None


def score(case: Case, response: dict[str, Any]) -> CaseScore:
    status = response.get("status", "")
    answer = response.get("answer") or ""
    plain = MARKER.sub("", answer)
    cited = [c.get("filename") for c in response.get("citations", [])]
    gap = bool(GAP_LINE.search(answer))
    forbidden = [p for p in case.forbidden if _search(p, plain)]

    if case.expect == "not_found":
        status_ok = status == "not_found" or (status == "answered" and gap)
        recall, missing, precision, coverage, structured = None, [], None, None, None
    else:
        status_ok = status == "answered"
        missing = [f.name for f in case.facts if not any(_search(p, plain) for p in f.any_of)]
        recall = (len(case.facts) - len(missing)) / len(case.facts) if case.facts else None
        allowed = {*case.documents, *case.allowed_documents}
        precision = (sum(f in allowed for f in cited) / len(cited)) if cited else None
        coverage = (
            sum(d in cited for d in case.documents) / len(case.documents)
            if case.documents
            else None
        )
        structured = (
            bool(STRUCTURE.search(answer)) or len(re.findall(r"[.!?](\s|$)", plain)) >= 3
            if case.detailed and status_ok
            else None
        )
    passed = status_ok and not forbidden and (recall is None or recall == 1.0)
    flags = quality_flags(case, status, answer, gap)
    usage = response.get("usage") or {}
    return CaseScore(
        id=case.id,
        category=case.category,
        status=status,
        status_ok=status_ok,
        fact_recall=recall,
        facts_missing=missing,
        forbidden_hits=forbidden,
        citation_precision=precision,
        citation_coverage=coverage,
        structured=structured,
        gap_line=gap,
        words=len(plain.split()),
        truncated=bool(response.get("truncated")),
        passed=passed,
        quality_flags=flags,
        clean=passed and not flags,
        neurons=usage.get("neurons"),
    )


_UNIT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def duplicated_facts(case: Case, answer: str) -> list[str]:
    """Required facts stated in two or more separate sentences, bullets or table rows."""
    units = [MARKER.sub("", u) for u in _UNIT_SPLIT.split(answer) if u.strip()]
    units = [u for u in units if not GAP_LINE.search(u)]
    return [
        f.name for f in case.facts if sum(any(_search(p, u) for p in f.any_of) for u in units) >= 2
    ]


def absence_citations(answer: str) -> int:
    """Sentences/lines that claim something is not stated AND carry a citation marker."""
    units = [u for u in _UNIT_SPLIT.split(answer) if u.strip()]
    return sum(1 for u in units if ABSENCE.search(u) and MARKER.search(u))


def quality_flags(case: Case, status: str, answer: str, gap: bool) -> list[str]:
    flags: list[str] = []
    if status == "answered" and EMPTY_GAP.search(answer):
        flags.append("empty_gap")
    if status == "answered" and absence_citations(answer):
        flags.append("absence_citation")
    if case.expect == "answer" and status == "answered":
        if gap and not case.partial:
            flags.append("unnecessary_gap")
        if case.partial and not gap:
            flags.append("missing_gap")
        if len(duplicated_facts(case, answer)) >= 2:
            flags.append("duplicated")
    if case.expect == "not_found" and status == "answered" and not case.partial_answer_ok:
        flags.append("gap_instead_of_not_found")
    return flags


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(scores: list[CaseScore]) -> dict[str, Any]:
    answerable = [s for s in scores if s.category != "unanswerable"]
    unanswerable = [s for s in scores if s.category == "unanswerable"]
    detailed = [s for s in scores if s.structured is not None]
    return {
        "cases": len(scores),
        "passed": sum(s.passed for s in scores),
        "status_accuracy": _mean([float(s.status_ok) for s in scores]),
        "fact_recall": _mean([s.fact_recall for s in answerable if s.fact_recall is not None]),
        "citation_precision": _mean(
            [s.citation_precision for s in answerable if s.citation_precision is not None]
        ),
        "citation_coverage": _mean(
            [s.citation_coverage for s in answerable if s.citation_coverage is not None]
        ),
        "unanswerable_handled": _mean([float(s.status_ok) for s in unanswerable]),
        "false_not_found": sum(s.status == "not_found" for s in answerable),
        "forbidden_claims": sum(bool(s.forbidden_hits) for s in scores),
        "structured_when_detailed": _mean([float(bool(s.structured)) for s in detailed]),
        "truncated": sum(s.truncated for s in scores),
        "clean": sum(s.clean for s in scores),
        "unnecessary_gap": sum("unnecessary_gap" in s.quality_flags for s in scores),
        "missing_gap": sum("missing_gap" in s.quality_flags for s in scores),
        "duplicated": sum("duplicated" in s.quality_flags for s in scores),
        "gap_instead_of_not_found": sum(
            "gap_instead_of_not_found" in s.quality_flags for s in scores
        ),
        "empty_gap": sum("empty_gap" in s.quality_flags for s in scores),
        "absence_citation": sum("absence_citation" in s.quality_flags for s in scores),
        "neurons_total": sum(s.neurons or 0.0 for s in scores),
    }


# --------------------------------------------------------------------------- self-test


def synthetic_responses(case: Case) -> dict[str, dict[str, Any]]:
    """A correct answer built from the case's own evidence, plus known-bad variants."""
    if case.expect == "not_found":
        good = {"status": "not_found", "answer": None, "citations": []}
        bad_answer = case.forbidden[0] if case.forbidden else "made-up claim"
        # A regex is not a sentence; use a plausible invented claim matching it where possible.
        invented = {
            "status": "answered",
            "answer": "It is $99, € 5, ₹ 10, 12 LPA, sponsors visas, CEO is X, founded by Y, "
            "is certified for hospitals, 5 per hour, deadline is soon, offers health insurance, "
            f"firmware 3.0 lasts 20 months [1]. ({bad_answer})",
            "citations": [{"filename": "x"}],
        }
        gap_only = {
            "status": "answered",
            "answer": "This is not stated in the documents [1].\n"
            "Not stated in the documents: the requested information.",
            "citations": [{"filename": "x"}],
        }
        if case.partial_answer_ok:  # a gap answer is acceptable here, so nothing to flag
            return {"good": good, "bad_status": invented}
        return {"good": good, "bad_status": invented, "flag_gap_instead_of_not_found": gap_only}
    names = {d: i + 1 for i, d in enumerate(case.documents)}
    lines = [f"- {ev.quote} [{names[ev.document]}]" for ev in case.evidence]
    body = f"{case.expected_answer} [1]\n" + "\n".join(lines)
    if case.partial:
        body += "\nNot stated in the documents: the part the sources do not cover."
    good = {
        "status": "answered",
        "answer": body,
        "citations": [{"filename": d} for d in case.documents],
    }
    gap_variant = (
        body.rsplit("\nNot stated", 1)[0]
        if case.partial
        else body + "\nNot stated in the documents: details nobody asked about."
    )
    repeated = body + "\n" + "\n".join(f"- Again: {ev.quote} [1]" for ev in case.evidence)
    return {
        "good": good,
        "flag_missing_gap" if case.partial else "flag_unnecessary_gap": {
            **good,
            "answer": gap_variant,
        },
        "flag_duplicated": {**good, "answer": repeated},
        "flag_empty_gap": {**good, "answer": body + "\nNot stated in the documents: nothing."},
        "flag_absence_citation": {
            **good,
            "answer": body + "\nThe warranty is not mentioned in the sources [1].",
        },
        "bad_status": {"status": "not_found", "answer": None, "citations": []},
        "bad_facts": {
            "status": "answered",
            "answer": "Something unrelated [1].",
            "citations": [{"filename": "unrelated.txt"}],
        },
    }


def selftest(cases: list[Case]) -> dict[str, Any]:
    good_pass = bad_fail = total_good = total_bad = flagged = total_flags = 0
    failures: list[str] = []
    for case in cases:
        variants = synthetic_responses(case)
        for name, resp in variants.items():
            s = score(case, resp)
            if name.startswith("flag_"):
                expected_flag = name.removeprefix("flag_")
                if expected_flag == "duplicated" and sum(not f.inferred for f in case.facts) < 2:
                    continue  # needs two quotable facts to be detectable
                total_flags += 1
                flagged += expected_flag in s.quality_flags
                if expected_flag not in s.quality_flags:
                    failures.append(f"{case.id}: {name} variant not flagged {s.quality_flags}")
                continue
            if name == "good":
                total_good += 1
                good_pass += s.passed
                if not s.passed:
                    failures.append(f"{case.id}: gold answer failed {asdict(s)}")
            else:
                total_bad += 1
                bad_fail += not s.passed
                if s.passed:
                    failures.append(f"{case.id}: {name} variant passed")
    return {
        "gold_passed": good_pass,
        "gold_total": total_good,
        "bad_rejected": bad_fail,
        "bad_total": total_bad,
        "flag_variants_detected": flagged,
        "flag_variants_total": total_flags,
        "failures": failures,
    }


# --------------------------------------------------------------------------- live


def run_live(
    cases: list[Case],
    corpora_files: dict[str, list[str]],
    base_url: str,
    max_calls: int,
    max_neurons: float,
) -> dict[str, Any]:  # pragma: no cover - live network path, never run in tests
    import httpx

    with httpx.Client(base_url=base_url, timeout=120) as client:
        docs = client.get("/api/documents").json()
        items = docs.get("documents", docs) if isinstance(docs, dict) else docs
        ready = {d["filename"]: d["id"] for d in items if d.get("status") == "ready"}
        missing = [f for files in corpora_files.values() for f in files if f not in ready]
        if missing:
            raise SystemExit(f"Not ready in the backend (upload them first): {missing}")
        scores: list[CaseScore] = []
        neurons = 0.0
        for n, case in enumerate(cases):
            if n >= max_calls or neurons >= max_neurons:
                print(f"Stopped at the cap after {n} calls ({neurons:.1f} Neurons).")
                break
            scope = [ready[f] for f in corpora_files[case.corpus]]
            r = client.post("/api/chat", json={"question": case.question, "document_ids": scope})
            body = r.json() if r.status_code == 200 else {"status": f"http_{r.status_code}"}
            s = score(case, body)
            neurons += s.neurons or 0.0
            scores.append(s)
    return {"summary": summarise(scores), "cases": [asdict(s) for s in scores]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--jd", type=Path, help="job-posting file for the dataset's jd corpus")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--max-neurons", type=float, default=0.0)
    args = ap.parse_args(argv)

    corpora_spec, cases = load_cases(args.dataset)
    expected_jd = Path(corpora_spec.get("jd", "")).name
    if args.jd is not None and args.jd.name != expected_jd:
        print(f"--jd must point to a file named {expected_jd!r}", file=sys.stderr)
        return 2
    jd_path = args.jd if args.jd is not None else default_jd_path(corpora_spec)
    selected = [c for c in cases if c.corpus == "sample" or jd_path is not None]

    if args.check:
        corpora = load_corpus(SAMPLE_DIR, jd_path)
        res = check_dataset(cases, corpora)
        print(json.dumps(asdict(res), indent=2))
        return 1 if res.issues else 0
    if args.selftest:
        out = selftest(selected)
        print(json.dumps(out, indent=2))
        return 1 if out["failures"] else 0

    if args.max_calls <= 0 or args.max_neurons <= 0:
        print("--live requires --max-calls and --max-neurons (both > 0)", file=sys.stderr)
        return 2
    files = {"sample": sorted(p.name for p in SAMPLE_DIR.iterdir() if p.suffix in {".txt", ".pdf"})}
    if jd_path is not None:
        files["jd"] = [jd_path.name]
    report = run_live(selected, files, args.base_url, args.max_calls, args.max_neurons)
    out_dir = REPORTS / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-answers-live")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

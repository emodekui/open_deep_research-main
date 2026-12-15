"""Typed decision artifacts and deterministic scoring for technical selection."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.open_deep_research.citations import extract_urls

MIN_EVIDENCE_COVERAGE = 0.6


class SelectionCandidate(BaseModel):
    id: str = ""
    name: str
    summary: str


class SelectionCriterion(BaseModel):
    id: str = ""
    name: str
    weight: int = Field(ge=1, le=5)
    rationale: str


class TechnicalSelectionFrame(BaseModel):
    decision: str
    scenario: str
    constraints: list[str]
    assumptions: list[str]
    candidates: list[SelectionCandidate] = Field(min_length=2, max_length=4)
    criteria: list[SelectionCriterion] = Field(min_length=4, max_length=7)


class CriterionAssessment(BaseModel):
    criterion_id: str
    score: int = Field(ge=1, le=5)
    confidence: Literal["low", "medium", "high"]
    evidence: list[str] = Field(default_factory=list)
    rationale: str


class CandidateAssessment(BaseModel):
    candidate_id: str
    constraint_status: Literal["pass", "fail", "uncertain"]
    constraint_rationale: str
    constraint_evidence: list[str] = Field(default_factory=list)
    scores: list[CriterionAssessment]


class SelectionAssessment(BaseModel):
    candidates: list[CandidateAssessment]
    evidence_gaps: list[str] = Field(default_factory=list)
    key_tradeoffs: list[str] = Field(default_factory=list)


def normalize_frame(frame: TechnicalSelectionFrame) -> TechnicalSelectionFrame:
    """Assign stable IDs so structured model output can be joined deterministically.
    给模型生成的候选方案和评估维度分配统一 ID，方便后续评分结果准确对应到它们。"""

    frame.candidates = [
        candidate.model_copy(update={"id": f"C{index}"})
        for index, candidate in enumerate(frame.candidates, start=1)
    ]
    frame.criteria = [
        criterion.model_copy(update={"id": f"K{index}"})
        for index, criterion in enumerate(frame.criteria, start=1)
    ]
    return frame


def _ranking_for_weights(
    frame: TechnicalSelectionFrame,
    assessment: SelectionAssessment,
    weights: dict[str, float],
) -> list[dict]:
    by_candidate = {item.candidate_id: item for item in assessment.candidates}
    ranking = []
    total_weight = sum(weights.values()) or 1
    for candidate in frame.candidates:
        result = by_candidate.get(candidate.id)
        scores = {item.criterion_id: item for item in result.scores} if result else {}
        weighted_total = 0.0
        covered_weight = 0.0
        confidence_values = {"low": 1, "medium": 2, "high": 3}
        weighted_confidence = 0.0
        for criterion in frame.criteria:
            score = scores.get(criterion.id)
            if score is None:
                continue
            weight = weights[criterion.id]
            if score.evidence and score.confidence != "low":
                weighted_total += score.score * weight
                covered_weight += weight
                weighted_confidence += confidence_values[score.confidence] * weight
        mean_score = weighted_total / covered_weight if covered_weight else None
        ranking.append(
            {
                "candidate_id": candidate.id,
                "candidate": candidate.name,
                "constraint_status": result.constraint_status if result else "uncertain",
                "constraint_rationale": result.constraint_rationale if result else "没有足够证据判断约束是否满足。",
                "weighted_score": round((mean_score - 1) * 25, 1) if mean_score is not None else None,
                "coverage": round(covered_weight / total_weight, 3),
                "confidence": round(weighted_confidence / covered_weight / 3, 3) if covered_weight else 0,
                "eligible": bool(
                    result
                    and result.constraint_status == "pass"
                    and mean_score is not None
                    and covered_weight / total_weight >= MIN_EVIDENCE_COVERAGE
                ),
                "scores": [
                    {
                        "criterion_id": item.criterion_id,
                        "score": item.score,
                        "confidence": item.confidence,
                        "evidence": item.evidence,
                        "evidence_supported": bool(item.evidence and item.confidence != "low"),
                        "rationale": item.rationale,
                    }
                    for item in result.scores
                ] if result else [],
            }
        )
    return sorted(
        ranking,
        key=lambda item: (item["eligible"], item["weighted_score"] or -1),
        reverse=True,
    )


def rank_selection(
    frame: TechnicalSelectionFrame,
    assessment: SelectionAssessment,
) -> dict:
    """Apply hard-constraint gates, weighted scoring, and one-at-a-time sensitivity tests."""
    base_weights = {criterion.id: float(criterion.weight) for criterion in frame.criteria}
    ranking = _ranking_for_weights(frame, assessment, base_weights)
    eligible = [item for item in ranking if item["eligible"]]
    winner_id = eligible[0]["candidate_id"] if eligible else None

    scenario_wins = 0
    scenario_count = 0
    if winner_id:
        for criterion in frame.criteria:
            for multiplier in (0.8, 1.2):
                adjusted = dict(base_weights)
                adjusted[criterion.id] *= multiplier
                adjusted_ranking = _ranking_for_weights(frame, assessment, adjusted)
                adjusted_winner = next((item for item in adjusted_ranking if item["eligible"]), None)
                scenario_count += 1
                scenario_wins += int(bool(adjusted_winner and adjusted_winner["candidate_id"] == winner_id))

    return {
        "ranking": ranking,
        "robustness": {
            "winner_id": winner_id,
            "weight_scenarios": scenario_count,
            "top_scenario_share": round(scenario_wins / scenario_count, 3) if scenario_count else 0,
            "stable": bool(scenario_count and scenario_wins == scenario_count),
        },
        "evidence_gaps": list(dict.fromkeys(assessment.evidence_gaps)),
        "key_tradeoffs": assessment.key_tradeoffs,
    }


def find_high_impact_evidence_gaps(
    frame: TechnicalSelectionFrame,
    assessment: SelectionAssessment,
) -> list[str]:
    """Find high-weight comparison cells that need a source or stronger confidence."""
    candidates = {item.id: item.name for item in frame.candidates}
    criteria = {item.id: item for item in frame.criteria}
    gaps = list(assessment.evidence_gaps)
    assessed_ids = {item.candidate_id for item in assessment.candidates}
    for candidate_id, candidate_name in candidates.items():
        if candidate_id not in assessed_ids:
            gaps.append(
                f"补齐候选方案“{candidate_name}”在全部高权重评估维度上的可核验证据和硬约束状态。"
            )
    for candidate in assessment.candidates:
        if frame.constraints and candidate.constraint_status == "uncertain":
            candidate_name = candidates.get(candidate.candidate_id)
            if candidate_name:
                gaps.append(
                    f"核查候选方案“{candidate_name}”是否满足明确的硬约束，并为每项结论提供可回查来源。"
                )
        candidate_name = candidates.get(candidate.candidate_id)
        if not candidate_name:
            continue
        scores = {item.criterion_id: item for item in candidate.scores}
        for criterion_id, criterion in criteria.items():
            score = scores.get(criterion_id)
            if criterion.weight < 4:
                continue
            if score is None or not score.evidence or score.confidence == "low":
                gaps.append(
                    f"核查候选方案“{candidate_name}”在“{criterion.name}”上的一手证据、"
                    "公开基准或官方规格；优先给出可直接复核的来源链接。"
                )
    return list(dict.fromkeys(gaps))[:8]


def validate_assessment_evidence(
    assessment: SelectionAssessment,
    findings: str,
    reference_material: list[dict[str, str]],
    hard_constraints: list[str] | None = None,
) -> SelectionAssessment:
    """Discard score citations that are not present in retrieved findings."""
    allowed_document_ids = {
        item.get("citation_id")
        for item in reference_material
        if item.get("citation_id") and item.get("content", "").strip()
    }
    allowed_urls = extract_urls(findings)
    for candidate in assessment.candidates:
        verified_constraint_evidence = []
        for reference in candidate.constraint_evidence:
            cited_documents = set(re.findall(r"\[(D\d+)\]", reference))
            cited_urls = extract_urls(reference)
            if cited_documents.intersection(allowed_document_ids) or cited_urls.intersection(allowed_urls):
                verified_constraint_evidence.append(reference)
        candidate.constraint_evidence = verified_constraint_evidence
        if hard_constraints == []:
            candidate.constraint_status = "pass"
        elif candidate.constraint_status in {"pass", "fail"} and not verified_constraint_evidence:
            candidate.constraint_status = "uncertain"
        for score in candidate.scores:
            verified = []
            for reference in score.evidence:
                cited_documents = set(re.findall(r"\[(D\d+)\]", reference))
                cited_urls = extract_urls(reference)
                if cited_documents.intersection(allowed_document_ids) or cited_urls.intersection(allowed_urls):
                    verified.append(reference)
            score.evidence = verified
    return assessment

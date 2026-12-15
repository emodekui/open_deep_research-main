"""Use explicit identifiers and document scope to refine fused attachment rankings."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any


_DASHES = str.maketrans({"‐": "-", "‑": "-", "–": "-", "−": "-"})
_IDENTIFIER = re.compile(
    r"(?<![a-z0-9_-])[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*[-_]\d[a-z0-9]*(?:\.\d+)*(?![a-z0-9_-]|\.\d)"
)
_LOOKUP_PREFIX = re.compile(
    r"(?:告警(?:代码|码|编号)?|错误码|故障码|工单(?:号|编号)?|编号|型号|只有|仅有|alarm code|ticket|model)"
    r"\s*:?\s*[\[【(（'\"“「]?\s*$"
)
_LOOKUP_SUFFIX = re.compile(r"^\s*[\]】)）'\"”」]?\s*(?:告警|工单|是什么|是什么意思|怎么处理|如何处理)")
_IDENTIFIER_JOIN = re.compile(r"\s*(?:、|,|和|与|及|and)\s*")
_PRODUCTION = re.compile(r"生产|线上|\bproduction\b")
_NON_PRODUCTION = re.compile(r"预演|演习|预发|测试环境|非生产|隔离(?:环境|集群)|\bstaging\b|\bsandbox\b")
_ENVIRONMENT = re.compile(
    r"^(?:适用环境|部署环境|环境|environment)\s*[:：]\s*"
    r"(生产|线上|预演|演习|预发|测试|隔离|非生产|production|staging|sandbox)"
    r"(?:环境|集群)?(?=\s|$|[,，。;；])",
    re.MULTILINE,
)
_TARGET_ENVIRONMENT = re.compile(
    r"实际(?:上)?(?:的)?(?:环境)?\s*(?:是|为|在)?\s*(生产|线上|预演|预发|测试环境|隔离环境)"
)
_CURRENT = re.compile(r"现行|当前(?:生效|有效|适用)(?:版本|规则|参数)?|最新(?:生产)?版本|实际(?:上)?\s*(?:是|为|在)?\s*(?:生产|线上)")
_HISTORICAL = re.compile(r"历史(?:告警|版本|规程)|旧演习|复盘(?:旧版|预演)|查(?:阅|看)已废止")
_OLD_REFERENCE = re.compile(r"旧版|历史版本|已废止|废止版|已停用|已失效|引用了(?:编号|版本)|参考了(?:编号|版本)")
_COMPARISON = re.compile(r"对比|比较|比对|差异|异同")
_VERSION = re.compile(r"(?<![a-z0-9])v\d+(?:\.\d+)*(?![a-z0-9]|\.\d)")
_VERSION_LABEL = re.compile(r"(?:版本(?:号)?|version)\s*[:：]\s*(v?\d+(?:\.\d+)*)(?![a-z0-9]|\.\d)")
_VERSION_REQUEST = re.compile(r"(?:按|使用|查阅|只看|指定|版本(?:号)?)\s*[:：]?\s*(v\d+(?:\.\d+)*)(?![a-z0-9]|\.\d)")
_INACTIVE_FILENAME = re.compile(r"已废止|已停用|已退役|已失效|待生效|未生效|\bdeprecated\b|\bretired\b")
_INACTIVE_HEADER = re.compile(
    r"(?:状态\s*(?:[:：为]|is)\s*|(?:版本|文件)\s*(?:已|为)\s*)"
    r"(?:已)?(?:废止|停用|退役|失效|待生效|未生效|草案|deprecated|retired)|"
    r"^status\s*[:：]\s*(?:deprecated|retired|draft)\b",
    re.MULTILINE,
)


@dataclass(frozen=True)
class QueryPriority:
    identifiers: frozenset[str] = frozenset()
    environment: str | None = None
    version: str | None = None
    current: bool = False

    @property
    def needs_document_scope(self) -> bool:
        return bool(self.environment or self.version or self.current)


@dataclass(frozen=True)
class _DocumentScope:
    environment: str | None = None
    version: str | None = None
    inactive: bool = False


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()


def _infer_environment(text: str) -> str | None:
    production = bool(_PRODUCTION.search(text))
    non_production = bool(_NON_PRODUCTION.search(text))
    if production == non_production:
        return None
    return "production" if production else "non_production"


def _lookup_identifiers(query: str) -> frozenset[str]:
    bare = query.strip(" \t\r\n?？。")
    if _IDENTIFIER.fullmatch(bare):
        return frozenset({bare})

    identifiers = set()
    previous_end = 0
    previous_was_lookup = False
    for match in _IDENTIFIER.finditer(query):
        prefix = query[:match.start()]
        is_lookup = bool(
            _LOOKUP_PREFIX.search(prefix)
            or _LOOKUP_SUFFIX.match(query[match.end():])
            or (previous_was_lookup and _IDENTIFIER_JOIN.fullmatch(query[previous_end:match.start()]))
        )
        if is_lookup:
            identifiers.add(match.group())
        previous_end = match.end()
        previous_was_lookup = is_lookup
    return frozenset(identifiers)


def query_priority(query: str) -> QueryPriority:
    query = _normalize(query)
    identifiers = _lookup_identifiers(query)
    production = bool(_PRODUCTION.search(query))
    non_production = bool(_NON_PRODUCTION.search(query))
    versions = set(_VERSION.findall(query))
    if _COMPARISON.search(query) and ((production and non_production) or len(versions) > 1 or _OLD_REFERENCE.search(query)):
        return QueryPriority(identifiers=identifiers)

    target_environment = _TARGET_ENVIRONMENT.search(query)
    environment = _infer_environment(target_environment.group(1) if target_environment else query)
    explicit_current = bool(_CURRENT.search(query) or (target_environment and environment == "production"))
    if explicit_current and _OLD_REFERENCE.search(query):
        identifiers = frozenset()
    requested = set(_VERSION_REQUEST.findall(query)) | {
        "v" + version.lstrip("v") for version in _VERSION_LABEL.findall(query)
    }
    version = next(iter(requested)) if len(requested) == 1 and not explicit_current else None
    if identifiers and not explicit_current and version is None:
        return QueryPriority(identifiers=identifiers)

    current = explicit_current or (environment == "production" and version is None and not _HISTORICAL.search(query))
    return QueryPriority(identifiers, environment, version, bool(current))


def _document_scope(filename: str, opening: str) -> _DocumentScope:
    filename = _normalize(filename)
    lines = [line.strip() for line in _normalize(opening).splitlines() if line.strip()][:4]
    header = "\n".join(lines)
    title = "\n".join([filename, *lines[:1]])
    if declared := _ENVIRONMENT.search(header):
        value = declared.group(1)
        environment = "production" if value in {"生产", "线上", "production"} else "non_production"
    else:
        environment = _infer_environment(title)
    labelled_version = _VERSION_LABEL.search(header)
    title_version = _VERSION.search(title)
    version = "v" + labelled_version.group(1).lstrip("v") if labelled_version else (
        title_version.group() if title_version else None
    )
    inactive = bool(_INACTIVE_FILENAME.search(filename) or _INACTIVE_HEADER.search(header))
    return _DocumentScope(environment, version, inactive)


def prioritize_chunks(
    chunks: list[dict[str, Any]], priority: QueryPriority, openings: dict[int, str],
) -> list[dict[str, Any]]:
    if not priority.identifiers and not priority.needs_document_scope:
        return chunks

    scopes = {}
    if priority.needs_document_scope:
        for chunk in chunks:
            document_id = chunk["document_id"]
            if document_id not in scopes:
                scopes[document_id] = _document_scope(chunk["filename"], openings.get(document_id, ""))

    def sort_key(chunk: dict[str, Any]) -> tuple[bool, bool, bool]:
        scope = scopes.get(chunk["document_id"], _DocumentScope())
        wrong_environment = scope.environment and priority.environment and scope.environment != priority.environment
        inactive = priority.current and scope.inactive
        wrong_version = priority.version is not None and scope.version != priority.version
        missing_identifier = priority.identifiers and priority.identifiers.isdisjoint(
            _IDENTIFIER.findall(_normalize(chunk["content"]))
        )
        return wrong_version, bool(wrong_environment or inactive), bool(missing_identifier)

    return sorted(chunks, key=sort_key)

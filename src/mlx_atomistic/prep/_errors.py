"""Structured import diagnostics for molecular topology and coordinate files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

ImportErrorCategory = Literal[
    "unsupported_term",
    "malformed_input",
    "missing_input",
    "schema_validation",
    "missing_dependency",
]

_UNSUPPORTED_PREFIX = "unsupported_terms:"


def _infer_category_from_codes(codes: Sequence[str]) -> ImportErrorCategory:
    if not codes:
        return "malformed_input"
    joined = ",".join(codes).lower()
    if "requires_" in joined:
        return "missing_dependency"
    if "missing_file" in joined or "not_found" in joined:
        return "missing_input"
    if "schema_validation" in joined:
        return "schema_validation"
    malformed_markers = (
        "malformed",
        "invalid_",
        "missing_",
        "duplicate_",
        "remainder",
        "record_outside_section",
    )
    if any(marker in joined for marker in malformed_markers):
        return "malformed_input"
    return "unsupported_term"


def _extract_prefixed_codes(raw_text: str) -> tuple[str, ...]:
    """Extract clean `unsupported_terms:` machine codes from a tag or formatted error."""

    text = raw_text.strip()
    if not text:
        return ()
    if " | " in text:
        segments = [seg.strip() for seg in text.split(" | ") if seg.strip()]
        tagged = [seg for seg in segments if seg.startswith(_UNSUPPORTED_PREFIX)]
        if tagged:
            text = tagged[-1]
    if text.startswith(_UNSUPPORTED_PREFIX):
        payload = text.removeprefix(_UNSUPPORTED_PREFIX)
        return tuple(term.strip() for term in payload.split(",") if term.strip())
    tokens: list[str] = []
    for word in text.split():
        cleaned_word = word.strip("[]()")
        if cleaned_word.startswith(_UNSUPPORTED_PREFIX):
            payload = cleaned_word.removeprefix(_UNSUPPORTED_PREFIX)
            for item in payload.split(","):
                term = item.strip().strip("[]()")
                if term:
                    tokens.append(term)
    return tuple(tokens)


class TopologyImportError(ValueError):
    """Raised when topology, parameter, or coordinate files cannot be imported."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        codes: Sequence[str] | None = None,
        category: ImportErrorCategory | None = None,
        path: str | Path | None = None,
        line_number: int | None = None,
        section: str | None = None,
        detail: str | None = None,
        label: str | None = None,
        legacy_blocker: str | None = None,
    ) -> None:
        inferred_codes = _extract_prefixed_codes(message) if message else ()
        legacy_codes = _extract_prefixed_codes(legacy_blocker) if legacy_blocker else ()

        clean_code = None if code is None else (code.strip() or None)
        resolved_codes: tuple[str, ...]
        if codes is not None:
            resolved_codes = tuple(str(item).strip() for item in codes if str(item).strip())
        elif clean_code is not None:
            resolved_codes = (clean_code,)
        elif inferred_codes:
            resolved_codes = inferred_codes
        else:
            resolved_codes = legacy_codes

        self.codes: tuple[str, ...] = resolved_codes
        self.code: str | None = (
            clean_code
            if clean_code is not None
            else (resolved_codes[0] if resolved_codes else None)
        )
        self.category: ImportErrorCategory = (
            category
            if category is not None
            else _infer_category_from_codes(resolved_codes or legacy_codes)
        )
        self.path: Path | None = None if path is None else Path(path)
        self.line_number: int | None = line_number
        self.section: str | None = section
        self.detail: str | None = detail
        self.label: str | None = label

        if legacy_blocker is not None:
            self.legacy_blocker: str | None = legacy_blocker
        elif message.startswith(_UNSUPPORTED_PREFIX):
            self.legacy_blocker = message
        elif resolved_codes:
            self.legacy_blocker = f"{_UNSUPPORTED_PREFIX}{','.join(resolved_codes)}"
        else:
            self.legacy_blocker = None

        has_context = any(item is not None for item in (path, line_number, section, detail, label))
        rendered = message if message and not has_context else self._format_human_message(message)
        super().__init__(rendered)

    def _format_human_message(self, base_message: str) -> str:
        subject = self.label or base_message or "Topology import failed"
        location_parts: list[str] = []
        if self.path is not None:
            location_parts.append(f"'{self.path}'")
        if self.line_number is not None:
            location_parts.append(f"line {self.line_number}")
        if self.section:
            location_parts.append(f"({self.section})")

        header = f"{subject} {' '.join(location_parts)}".strip() if location_parts else subject
        if self.label and base_message and self.detail:
            effective_detail: str | None = f"{base_message} ({self.detail})"
        elif self.detail:
            effective_detail = self.detail
        elif self.label and base_message:
            effective_detail = base_message
        else:
            effective_detail = None
        body = f"{header}: {effective_detail}" if effective_detail else header

        trailers: list[str] = []
        joined_codes = ",".join(self.codes)
        if self.codes and (
            self.legacy_blocker is None
            or self.legacy_blocker != f"{_UNSUPPORTED_PREFIX}{joined_codes}"
        ):
            label_key = "code" if len(self.codes) == 1 else "codes"
            trailers.append(f"{label_key}: {joined_codes}")
        if self.legacy_blocker and self.legacy_blocker not in body:
            trailers.append(self.legacy_blocker)
        if trailers:
            return f"{body} | {' | '.join(trailers)}"
        return body

    @property
    def blocker_string(self) -> str:
        """Return the machine-readable blocker tag without human prose."""

        if self.legacy_blocker:
            return self.legacy_blocker
        if self.codes:
            return f"{_UNSUPPORTED_PREFIX}{','.join(self.codes)}"
        return str(self)

    @property
    def legacy_term_codes(self) -> tuple[str, ...]:
        """Return compatibility codes stripped of the `unsupported_terms:` prefix."""

        if self.legacy_blocker:
            extracted = _extract_prefixed_codes(self.legacy_blocker)
            if extracted:
                return extracted
        return self.codes

    @property
    def unsupported_term_codes(self) -> tuple[str, ...]:
        """Return codes representing genuinely unsupported force-field terms."""

        if self.category == "unsupported_term":
            return self.codes
        return ()


def extract_blocker_tags(error: TopologyImportError | str) -> list[str]:
    """Extract normalized `unsupported_terms:<code>` tags from an error or string."""

    if isinstance(error, TopologyImportError):
        codes = error.legacy_term_codes
        if codes and (error.legacy_blocker or "").startswith(_UNSUPPORTED_PREFIX):
            return [f"{_UNSUPPORTED_PREFIX}{item}" for item in codes]
        return []
    return [f"{_UNSUPPORTED_PREFIX}{item}" for item in _extract_prefixed_codes(error)]


def extract_unsupported_term_names(error: TopologyImportError | str) -> tuple[str, ...]:
    """Extract clean compatibility term identifiers from an error or blocker string."""

    if isinstance(error, TopologyImportError):
        if (error.legacy_blocker or "").startswith(_UNSUPPORTED_PREFIX):
            return error.legacy_term_codes
        text = str(error)
    else:
        text = error

    codes = _extract_prefixed_codes(text)
    if codes:
        return codes
    if text.startswith("unsupported AMBER 1-4 scaling"):
        return ("amber_invalid_14_scaling",)
    if text.startswith("unsupported AMBER exclusions"):
        return ("amber_malformed_exclusions",)
    if text.startswith("unsupported AMBER periodic box"):
        return ("amber_invalid_periodic_box",)
    return ()

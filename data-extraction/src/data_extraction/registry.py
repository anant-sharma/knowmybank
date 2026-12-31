"""Official Indian bank source registry and URL/authority classification helpers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import yaml

from data_extraction.models import (
    AUTHORITY_PRECEDENCE,
    BankConfig,
    ProductCategory,
    RegistryConfig,
    SourceType,
)


def load_registry(config_path: Path) -> RegistryConfig:
    """Load and validate the bank source registry YAML file."""
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return RegistryConfig.model_validate(raw)


def canonicalize_url(url: str) -> str:
    """Normalize URL by stripping fragment and trailing slash noise."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def compute_doc_id(bank_code: str, source_identifier: str) -> str:
    """Compute a deterministic, Pinecone-safe document ID."""
    norm = f"{bank_code.upper()}::{source_identifier.strip().lower()}"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"{bank_code.lower()}-{digest}"


def is_official_url(url: str, bank: BankConfig) -> bool:
    """Return True if URL belongs to one of the bank's official domains."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = parsed.netloc.lower().split(":")[0]
    if not host:
        return False
    for domain in bank.official_domains:
        d = domain.lower().lstrip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


def get_bank(registry: RegistryConfig, bank_code: str) -> BankConfig:
    """Look up a bank configuration by code (case-insensitive)."""
    target = bank_code.upper()
    for bank in registry.banks:
        if bank.code.upper() == target:
            return bank
    available = ", ".join(b.code for b in registry.banks)
    raise ValueError(f"Unknown bank code '{bank_code}'. Available: {available}")


def infer_source_type(
    url_or_name: str,
    *,
    content_type: str = "",
    fallback: SourceType = SourceType.PRODUCT_HTML,
) -> SourceType:
    """Infer authority source type from URL/filename and MIME type."""
    low = url_or_name.lower()
    is_pdf = low.endswith(".pdf") or ".pdf?" in low or "application/pdf" in content_type.lower()

    if is_pdf:
        if any(k in low for k in ("mitc", "most-important-terms", "most_important_terms")):
            return SourceType.MITC_PDF
        if any(
            k in low
            for k in (
                "schedule-of-charges",
                "schedule_of_charges",
                "service-charges",
                "fees-and-charges",
                "tariff",
            )
        ) or re.search(r"(?<![a-z0-9])soc(?![a-z0-9])", low):
            return SourceType.SOC_PDF
        if any(k in low for k in ("kfs", "key-fact", "key_fact")):
            return SourceType.KFS_PDF
        return SourceType.MANUAL_PDF if fallback == SourceType.MANUAL_PDF else SourceType.MITC_PDF

    if any(
        k in low
        for k in ("mitc", "terms-and-conditions", "fees-and-charges", "schedule-of-charges", "soc")
    ):
        return SourceType.OFFICIAL_TERMS_HTML

    return fallback


def infer_product_category(
    url_or_name: str,
    fallback: ProductCategory = ProductCategory.GENERAL,
) -> ProductCategory:
    """Infer product category from URL/filename keywords."""
    low = url_or_name.lower()
    if any(k in low for k in ("credit-card", "credit_card", "creditcard", "sbicard")):
        return ProductCategory.CREDIT_CARD
    if any(k in low for k in ("debit-card", "debit_card", "debitcard")):
        return ProductCategory.DEBIT_CARD
    if any(k in low for k in ("saving-account", "savings-account", "savings_account", "mab")):
        return ProductCategory.SAVINGS_ACCOUNT
    if any(k in low for k in ("loan", "mortgage", "emi")):
        return ProductCategory.LOAN
    return fallback


def authority_score_for(source_type: SourceType) -> int:
    return AUTHORITY_PRECEDENCE.get(source_type, 30)

"""Pydantic v2 contracts shared across dataset builders, Kaggle training, evals, and llama.cpp GBNF."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# Stage 2 locked metadata constants
BASE_MODEL_ID = "Qwen/Qwen3-1.7B"
EMBEDDING_MODEL_ID = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
PINECONE_INDEX_NAME = "knowmybank-docs"
PINECONE_SOURCE_NAMESPACE = "indian-banks-v1"
PINECONE_CLEAN_NAMESPACE = "indian-banks-v2"
OOD_HOLDOUT_BANKS = ("KOTAK", "HSBC")
NON_THINKING_SYSTEM_NOTE = (
    "Respond directly with no chain-of-thought or <think> tags. "
    "Follow the required schema strictly."
)


class LabelSource(str, Enum):
    RULE_VERIFIED = "rule_verified"
    TEACHER_PENDING = "teacher_pending"
    TEACHER_VERIFIED = "teacher_verified"
    HUMAN_GOLD = "human_gold"


class ProductCategory(str, Enum):
    CREDIT_CARD = "credit_card"
    SAVINGS_ACCOUNT = "savings_account"
    DEBIT_CARD = "debit_card"
    LOAN = "loan"
    GENERAL = "general"


class FactType(str, Enum):
    JOINING_FEE = "joining_fee"
    ANNUAL_FEE = "annual_fee"
    FEE_WAIVER = "fee_waiver"
    MAB_AMB = "mab_amb"
    NON_MAINTENANCE_FEE = "non_maintenance_fee"
    REWARD_RATE = "reward_rate"
    REWARD_CAP = "reward_cap"
    FOREX_MARKUP = "forex_markup"
    LOUNGE_ACCESS = "lounge_access"
    FUEL_SURCHARGE_WAIVER = "fuel_surcharge_waiver"
    INTEREST_RATE_APR = "interest_rate_apr"
    LATE_PAYMENT_FEE = "late_payment_fee"
    CASH_ADVANCE_FEE = "cash_advance_fee"
    ATM_CHARGE = "atm_charge"
    CHEQUE_RETURN_CHARGE = "cheque_return_charge"
    EXCLUSION = "exclusion"
    MILESTONE_BENEFIT = "milestone_benefit"
    OTHER_CHARGE = "other_charge"


class LocationTier(str, Enum):
    METRO = "metro"
    URBAN = "urban"
    SEMI_URBAN = "semi_urban"
    RURAL = "rural"
    ALL = "all"


class CardNetwork(str, Enum):
    VISA = "visa"
    MASTERCARD = "mastercard"
    RUPAY = "rupay"
    AMEX = "amex"
    DINERS = "diners"
    ANY = "any"


# --- Dataset A: Structured Page Extraction ---


class ExtractedFact(BaseModel):
    fact_type: FactType
    product_name: str | None = None
    value_text: str = Field(..., min_length=1, description="Exact numeric/rule expression from excerpt")
    unit: Literal["INR", "PERCENT", "POINTS_PER_100", "VISITS", "DAYS", "TEXT"] = "TEXT"
    gst_exclusive: bool | None = None
    location_tier: LocationTier | None = None
    card_network: CardNetwork | None = None
    cap_or_condition: str | None = None
    effective_date: str | None = None
    page_number: int = Field(..., ge=1)
    excerpt: str = Field(..., min_length=8, description="Verbatim contiguous substring from page text")


class PageExtractionOutput(BaseModel):
    bank_code: str
    product_category: ProductCategory
    page_number: int = Field(..., ge=1)
    has_extractable_facts: bool
    facts: list[ExtractedFact] = Field(default_factory=list)
    abstain_reason: str | None = None


# --- Dataset B: Product / Variant Resolver ---


class ResolverOutput(BaseModel):
    action: Literal["resolved", "clarify", "not_found"]
    bank_code: str | None = None
    product_category: ProductCategory | None = None
    canonical_product: str | None = None
    candidate_options: list[str] = Field(default_factory=list)
    clarifying_question: str | None = None


# --- Dataset C: Tool-Calling Router (Zero LLM Math) ---


class ToolName(str, Enum):
    LOOKUP_PRODUCT = "lookup_product"
    SEARCH_CHARGES = "search_charges"
    PREPARE_COMPARISON = "prepare_comparison"
    OPTIMIZE_CARD = "optimize_card"
    CLARIFY = "clarify"


class RouterToolCall(BaseModel):
    tool: ToolName
    bank_codes: list[str] = Field(default_factory=list)
    product_category: ProductCategory | None = None
    product_names: list[str] = Field(default_factory=list)
    source_types: list[str] = Field(default_factory=list)
    query: str = ""
    spend_category: str | None = None
    spend_amount_inr: float | None = None
    location_tier: LocationTier | None = None
    clarifying_question: str | None = None


# --- Dataset D: Grounded Synthesis & Abstention ---


class Citation(BaseModel):
    doc_id: str
    bank_code: str
    source_type: str
    page_number: int = Field(..., ge=1)
    quote: str = Field(..., min_length=5)


class GroundedAnswerOutput(BaseModel):
    status: Literal["answered", "abstained", "conflict_resolved"]
    answer: str = Field(..., min_length=5)
    citations: list[Citation] = Field(default_factory=list)
    authority_note: str | None = None
    abstain_reason: str | None = None


def export_json_schemas(output_dir: Path) -> list[Path]:
    """Export JSON Schemas for llama-server constrained decoding and evals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets: dict[str, type[BaseModel]] = {
        "page_extraction.schema.json": PageExtractionOutput,
        "resolver_output.schema.json": ResolverOutput,
        "router_tool_call.schema.json": RouterToolCall,
        "grounded_answer.schema.json": GroundedAnswerOutput,
    }
    written: list[Path] = []
    for filename, model_cls in targets.items():
        path = output_dir / filename
        path.write_text(json.dumps(model_cls.model_json_schema(), indent=2), encoding="utf-8")
        written.append(path)
    return written

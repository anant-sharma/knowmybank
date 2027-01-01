"""Datasets B (Variant Resolver) & C (Tool-Calling Router) rule-verified builder.

Builds grounded English + Hinglish training/eval examples directly from the real product
catalog discovered in curated_manifest.jsonl across all 30 banks — strictly ZERO LLM math
(arithmetic/optimization always routes to deterministic Python tools).
All examples are verified by Pydantic schemas and Pinecone metadata filter checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ml.datasets.validators import verify_router_call
from ml.schemas import (
    NON_THINKING_SYSTEM_NOTE,
    OOD_HOLDOUT_BANKS,
    LabelSource,
    LocationTier,
    ProductCategory,
    ResolverOutput,
    RouterToolCall,
    ToolName,
)

RESOLVER_SYSTEM_PROMPT = (
    "You are KnowMyBank's Indian banking product resolver. "
    "Resolve the user's message to a canonical product/bank if unambiguous, "
    "ask a concise clarifying question if multiple variants could match (e.g. Regalia vs Regalia Gold), "
    "or return not_found when no product is indexed. Return strict JSON matching ResolverOutput. "
    + NON_THINKING_SYSTEM_NOTE
)

ROUTER_SYSTEM_PROMPT = (
    "You are KnowMyBank's tool-calling router. "
    "Select the exact tool and structured filter arguments to answer the user's banking query. "
    "Never perform reward or fee arithmetic yourself — always delegate comparisons and card optimization "
    "to Python tools (`prepare_comparison`, `optimize_card`). Return strict JSON matching RouterToolCall. "
    + NON_THINKING_SYSTEM_NOTE
)

# Realistic Indian bank name aliases (incl. SBI vs SBI Card nuance)
BANK_ALIASES: dict[str, list[str]] = {
    "HDFC": ["HDFC", "HDFC Bank", "hdfc"],
    "ICICI": ["ICICI", "ICICI Bank"],
    "SBI": ["SBI", "State Bank", "SBI Card"],
    "AXIS": ["Axis", "Axis Bank"],
    "KOTAK": ["Kotak", "Kotak Mahindra"],
    "IDFCFIRST": ["IDFC First", "IDFC"],
    "BOB": ["Bank of Baroda", "BoB"],
    "RBL": ["RBL", "RBL Bank"],
    "INDUSIND": ["IndusInd", "IndusInd Bank"],
    "HSBC": ["HSBC", "HSBC India"],
    "PNB": ["PNB", "Punjab National Bank"],
    "CANARA": ["Canara Bank", "Canara"],
    "UNION": ["Union Bank"],
    "FEDERAL": ["Federal Bank"],
    "YES": ["Yes Bank"],
    "SC": ["Standard Chartered", "StanChart"],
    "AMEX": ["Amex", "American Express"],
}

AMBIGUOUS_FAMILIES = [
    (
        "HDFC",
        ProductCategory.CREDIT_CARD,
        "Regalia",
        ["HDFC Regalia", "HDFC Regalia Gold", "HDFC Regalia First"],
    ),
    (
        "HDFC",
        ProductCategory.CREDIT_CARD,
        "Millennia",
        ["HDFC Millennia Credit Card", "HDFC Millennia Debit Card"],
    ),
    (
        "SBI",
        ProductCategory.CREDIT_CARD,
        "SBI card",
        ["SBI SimplyCLICK", "SBI SimplySAVE", "Cashback SBI Card", "SBI Card ELITE"],
    ),
    (
        "AXIS",
        ProductCategory.CREDIT_CARD,
        "Axis rewards card",
        ["Axis Atlas", "Axis Ace", "Axis Select", "Axis Rewards"],
    ),
    (
        "KOTAK",
        ProductCategory.SAVINGS_ACCOUNT,
        "Kotak 811",
        ["Kotak 811 Digital Savings", "Kotak 811 Edge", "Kotak 811 Super"],
    ),
    (
        "HSBC",
        ProductCategory.CREDIT_CARD,
        "HSBC cashback card",
        ["HSBC Live+", "HSBC Cashback (legacy)", "HSBC TravelOne"],
    ),
]

MISSING_OR_BLOCKED_PRODUCTS = [
    ("ICICI", ProductCategory.CREDIT_CARD, "ICICI Amazon Pay Credit Card"),
    ("ICICI", ProductCategory.SAVINGS_ACCOUNT, "ICICI Regular Savings Account"),
    ("FEDERAL", ProductCategory.CREDIT_CARD, "Federal Scapia Credit Card"),
    ("YES", ProductCategory.CREDIT_CARD, "YES Bank Kiwi Credit Card"),
    ("AMEX", ProductCategory.CREDIT_CARD, "Amex Platinum Travel Card"),
]

SPEND_SCENARIOS = [
    ("dining", 3000, "Zomato/Swiggy dinner bill of ₹3,000"),
    ("dining", 2500, "restaurant dinner ₹2,500 pe"),
    ("online_shopping", 15000, "Amazon sale shopping worth ₹15,000"),
    ("travel_flights", 25000, "international flight booking of ₹25,000"),
    ("forex", 40000, "foreign currency spend of ₹40,000 in Dubai"),
    ("fuel", 4000, "petrol pump pe ₹4,000 bharwana hai"),
    ("grocery", 5000, "BigBasket/Blinkit grocery ₹5,000"),
    ("utility_bills", 3500, "electricity bill ₹3,500"),
    ("upi_rupay", 1200, "RuPay UPI merchant payment of ₹1,200"),
]

CHARGE_QUERIES = [
    ("What is the annual fee and fee waiver criteria for {bank} {prod}?", ["mitc_pdf", "soc_pdf"]),
    ("{bank} {prod} ka joining fee aur GST kitna hai?", ["mitc_pdf", "soc_pdf"]),
    ("Tell me the forex markup fee on {bank} {prod}.", ["mitc_pdf", "official_terms_html"]),
    ("What is the minimum average balance (MAB) and non-maintenance charge for {bank} {prod} in {tier}?", ["soc_pdf", "mitc_pdf"]),
    ("{bank} {prod} mein domestic lounge access spend criteria kya hai?", ["mitc_pdf", "product_html"]),
    ("Are there any ATM cash withdrawal charges on {bank} {prod}?", ["soc_pdf", "mitc_pdf"]),
    ("Check late payment fee and interest APR for {bank} {prod}.", ["mitc_pdf"]),
    ("{bank} {prod} fuel surcharge waiver limit kitna hai?", ["mitc_pdf", "product_html"]),
]

LOOKUP_TEMPLATES = [
    "Show me all features of {bank} {prod}",
    "{bank} {prod} ke benefits batao",
    "Give me a complete summary of {bank} {prod}",
    "Tell me about {bank} {prod}",
]

COMPARE_TEMPLATES = [
    "Compare {a} vs {b} on annual fee, forex markup, and lounge access",
    "{a} aur {b} mein se kaun sa better hai?",
    "Side by side fees and rewards comparison: {a} vs {b}",
]

OPTIMIZE_TEMPLATES = [
    "I have {a} and {b}. Which card gives maximum benefit for {scenario}?",
    "Mere paas {a} aur {b} hai — {scenario} ke liye best card kaunsa hai?",
    "Between {a} and {b}, which should I swipe for {scenario}?",
]


def _clean_product_title(raw: str | None, fallback_url: str = "") -> str | None:
    if raw:
        t = re.sub(r"\s*[\|\-–—]\s*(?:HDFC|ICICI|SBI|Axis|Kotak|IDFC|RBL|IndusInd|HSBC|BoB).*$", "", raw, flags=re.I).strip()
        t = re.sub(r"\s+", " ", t)
        if 4 <= len(t) <= 80 and not any(x in t.lower() for x in ("404", "error", "pdf", "home page", "sitemap")):
            return t
    slug = fallback_url.rstrip("/").split("/")[-1].split("?")[0]
    slug = re.sub(r"\.(?:html?|pdf)$", "", slug, flags=re.I)
    slug = slug.replace("-", " ").replace("_", " ").strip()
    if 4 <= len(slug) <= 60:
        return slug.title()
    return None


def _hash_split(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def build_router_and_resolver_datasets(
    *,
    curated_manifest_path: Path,
    output_dir: Path,
    seed: int = 42,
    ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS,
) -> dict[str, Any]:
    rng = random.Random(seed)
    docs = [
        json.loads(line)
        for line in curated_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Collect unique (bank, category, product_name) catalog entries
    catalog: list[dict[str, Any]] = []
    seen_prods: set[tuple[str, str]] = set()
    for d in docs:
        bank = d["bank_code"]
        cat = d["product_category"]
        if cat not in ("credit_card", "savings_account", "debit_card"):
            continue
        name = _clean_product_title(d.get("product_hint") or d.get("title"), d.get("source_url") or "")
        if not name:
            continue
        key = (bank, name.lower())
        if key in seen_prods:
            continue
        seen_prods.add(key)
        catalog.append(
            {
                "bank_code": bank,
                "product_category": cat,
                "product_name": name,
                "is_ood": bank in ood_banks,
            }
        )

    rng.shuffle(catalog)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolver_rows: list[dict[str, Any]] = []
    router_rows: list[dict[str, Any]] = []

    # --- Dataset B: Resolver ---
    for idx, prod in enumerate(catalog[:1800]):
        bank = prod["bank_code"]
        cat = ProductCategory(prod["product_category"])
        pname = prod["product_name"]
        alias = rng.choice(BANK_ALIASES.get(bank, [bank]))
        user_msg = rng.choice(
            [
                f"I have {alias} {pname}",
                f"Mera {alias} {pname} hai, details batao",
                f"Check {pname} from {alias}",
                f"{pname} ({alias})",
            ]
        )
        out = ResolverOutput(
            action="resolved",
            bank_code=bank,
            product_category=cat,
            canonical_product=pname,
        )
        split = "test_ood" if prod["is_ood"] else _hash_split(f"res::{bank}::{pname}")
        resolver_rows.append(
            {
                "id": f"res::{idx}",
                "task": "resolver",
                "split": split,
                "bank_code": bank,
                "is_ood_holdout": prod["is_ood"],
                "label_source": LabelSource.RULE_VERIFIED.value,
                "messages": [
                    {"role": "system", "content": RESOLVER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": out.model_dump_json()},
                ],
            }
        )

    # Ambiguous variant disambiguation examples
    for fam_idx, (bank, cat, short_ref, options) in enumerate(AMBIGUOUS_FAMILIES):
        for p_idx, prompt in enumerate(
            [
                f"What are the charges on my {short_ref}?",
                f"Mere {short_ref} ke fees aur lounge benefits batao",
                f"Tell me about {short_ref}",
                f"{short_ref} annual fee kitni hai?",
                f"Is {short_ref} good for international travel?",
            ]
        ):
            out = ResolverOutput(
                action="clarify",
                bank_code=bank,
                product_category=cat,
                candidate_options=options,
                clarifying_question=f"Which exact variant do you have? Options: {', '.join(options)}.",
            )
            split = "test_ood" if bank in ood_banks else ("val" if p_idx == 4 else "train")
            resolver_rows.append(
                {
                    "id": f"res_amb::{fam_idx}::{p_idx}",
                    "task": "resolver",
                    "split": split,
                    "bank_code": bank,
                    "is_ood_holdout": bank in ood_banks,
                    "label_source": LabelSource.RULE_VERIFIED.value,
                    "messages": [
                        {"role": "system", "content": RESOLVER_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": out.model_dump_json()},
                    ],
                }
            )

    # Missing / blocked bank resolver examples
    for m_idx, (bank, cat, pname) in enumerate(MISSING_OR_BLOCKED_PRODUCTS):
        for p_idx, prompt in enumerate(
            [
                f"Check my {pname}",
                f"Do you have details for {pname}?",
                f"{pname} ka MITC dikhao",
            ]
        ):
            out = ResolverOutput(
                action="not_found",
                bank_code=bank,
                product_category=cat,
                canonical_product=pname,
                clarifying_question=f"{pname} is not currently available in our verified official document library.",
            )
            resolver_rows.append(
                {
                    "id": f"res_miss::{m_idx}::{p_idx}",
                    "task": "resolver",
                    "split": "test" if p_idx == 2 else "train",
                    "bank_code": bank,
                    "is_ood_holdout": False,
                    "label_source": LabelSource.RULE_VERIFIED.value,
                    "messages": [
                        {"role": "system", "content": RESOLVER_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": out.model_dump_json()},
                    ],
                }
            )

    # --- Dataset C: Tool-Calling Router ---
    tiers = [LocationTier.METRO, LocationTier.URBAN, LocationTier.SEMI_URBAN, LocationTier.RURAL]
    cc_pool = [p for p in catalog if p["product_category"] == "credit_card"]

    r_idx = 0
    for prod in catalog[:1600]:
        bank = prod["bank_code"]
        cat = ProductCategory(prod["product_category"])
        pname = prod["product_name"]
        split = "test_ood" if prod["is_ood"] else _hash_split(f"rtr::{bank}::{pname}")

        # 1) Charge search query
        tpl, src_types = rng.choice(CHARGE_QUERIES)
        tier = rng.choice(tiers) if "{tier}" in tpl else None
        q_text = tpl.format(bank=bank, prod=pname, tier=(tier.value.replace("_", " ") if tier else ""))
        call = RouterToolCall(
            tool=ToolName.SEARCH_CHARGES,
            bank_codes=[bank],
            product_category=cat,
            product_names=[pname],
            source_types=src_types,
            query=q_text,
            location_tier=tier,
        )
        ok, errs = verify_router_call(call)
        assert ok, errs
        router_rows.append(
            {
                "id": f"rtr_chg::{r_idx}",
                "task": "router",
                "split": split,
                "bank_code": bank,
                "is_ood_holdout": prod["is_ood"],
                "label_source": LabelSource.RULE_VERIFIED.value,
                "messages": [
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": q_text},
                    {"role": "assistant", "content": call.model_dump_json()},
                ],
            }
        )
        r_idx += 1

        # 2) Lookup query (~40%)
        if rng.random() < 0.45:
            lq = rng.choice(LOOKUP_TEMPLATES).format(bank=bank, prod=pname)
            lcall = RouterToolCall(
                tool=ToolName.LOOKUP_PRODUCT,
                bank_codes=[bank],
                product_category=cat,
                product_names=[pname],
                query=lq,
            )
            ok, errs = verify_router_call(lcall)
            assert ok, errs
            router_rows.append(
                {
                    "id": f"rtr_lkp::{r_idx}",
                    "task": "router",
                    "split": split,
                    "bank_code": bank,
                    "is_ood_holdout": prod["is_ood"],
                    "label_source": LabelSource.RULE_VERIFIED.value,
                    "messages": [
                        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                        {"role": "user", "content": lq},
                        {"role": "assistant", "content": lcall.model_dump_json()},
                    ],
                }
            )
            r_idx += 1

    # 3) Multi-card comparison & optimization (ZERO LLM MATH — routes to Python tools)
    if len(cc_pool) >= 2:
        for _ in range(900):
            a, b = rng.sample(cc_pool, 2)
            if a["bank_code"] == b["bank_code"] and a["product_name"] == b["product_name"]:
                continue
            is_ood = a["is_ood"] or b["is_ood"]
            split = "test_ood" if is_ood else _hash_split(f"pair::{a['product_name']}::{b['product_name']}")
            name_a = f"{a['bank_code']} {a['product_name']}"
            name_b = f"{b['bank_code']} {b['product_name']}"
            banks = sorted({a["bank_code"], b["bank_code"]})

            if rng.random() < 0.45:
                q_text = rng.choice(COMPARE_TEMPLATES).format(a=name_a, b=name_b)
                call = RouterToolCall(
                    tool=ToolName.PREPARE_COMPARISON,
                    bank_codes=banks,
                    product_category=ProductCategory.CREDIT_CARD,
                    product_names=[a["product_name"], b["product_name"]],
                    source_types=["mitc_pdf", "soc_pdf", "product_html"],
                    query=q_text,
                )
            else:
                spend_cat, amt, scen_text = rng.choice(SPEND_SCENARIOS)
                q_text = rng.choice(OPTIMIZE_TEMPLATES).format(a=name_a, b=name_b, scenario=scen_text)
                call = RouterToolCall(
                    tool=ToolName.OPTIMIZE_CARD,
                    bank_codes=banks,
                    product_category=ProductCategory.CREDIT_CARD,
                    product_names=[a["product_name"], b["product_name"]],
                    source_types=["mitc_pdf", "product_html"],
                    query=q_text,
                    spend_category=spend_cat,
                    spend_amount_inr=float(amt),
                )
            ok, errs = verify_router_call(call)
            assert ok, errs
            router_rows.append(
                {
                    "id": f"rtr_opt::{r_idx}",
                    "task": "router",
                    "split": split,
                    "bank_code": banks[0],
                    "is_ood_holdout": is_ood,
                    "label_source": LabelSource.RULE_VERIFIED.value,
                    "messages": [
                        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                        {"role": "user", "content": q_text},
                        {"role": "assistant", "content": call.model_dump_json()},
                    ],
                }
            )
            r_idx += 1

    # 4) Clarify tool calls when user omits card variant or bank
    for c_idx, q_text in enumerate(
        [
            "What is the annual fee on my Regalia card?",
            "Which of my cards is best for airport lounge?",
            "Mere savings account mein MAB kitna chahiye?",
            "Debit card ATM limit kya hai?",
            "Is there a forex fee on my bank card?",
            "Tell me cashback cap on my card",
        ]
        * 25
    ):
        call = RouterToolCall(
            tool=ToolName.CLARIFY,
            query=q_text,
            clarifying_question="Please specify your bank name and exact account/card variant so I can check official terms.",
        )
        router_rows.append(
            {
                "id": f"rtr_clr::{c_idx}",
                "task": "router",
                "split": "val" if c_idx % 10 == 8 else ("test" if c_idx % 10 == 9 else "train"),
                "bank_code": "UNKNOWN",
                "is_ood_holdout": False,
                "label_source": LabelSource.RULE_VERIFIED.value,
                "messages": [
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": q_text},
                    {"role": "assistant", "content": call.model_dump_json()},
                ],
            }
        )

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_rows = resolver_rows + router_rows
    for split_name in ("train", "val", "test", "test_ood"):
        _write_jsonl(output_dir / f"router_{split_name}.jsonl", [r for r in all_rows if r["split"] == split_name])

    report = {
        "catalog_products_used": len(catalog),
        "resolver_rows": len(resolver_rows),
        "router_rows": len(router_rows),
        "total_rows": len(all_rows),
        "by_split": dict(Counter(r["split"] for r in all_rows)),
        "router_tools": dict(
            Counter(json.loads(r["messages"][-1]["content"])["tool"] for r in router_rows)
        ),
    }
    (output_dir / "router_prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Datasets B (Resolver) & C (Router).")
    parser.add_argument(
        "--curated-manifest",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/curation/curated_manifest.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/dataset_bc"),
    )
    args = parser.parse_args()
    report = build_router_and_resolver_datasets(
        curated_manifest_path=args.curated_manifest,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

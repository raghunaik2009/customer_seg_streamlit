"""LLM helpers for the segmentation POC.

* Builds a small, computed fact payload per customer (no names, no age, no raw transactions).
* Calls Azure OpenAI / Azure AI Foundry when AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT are set.
* Otherwise uses a deterministic offline template, so the demo never breaks.
* Next best action: the LLM may only choose products from the PRODUCTS list below (invented, synthetic catalogue).
Only synthetic data may be sent to a model.
"""
import json, os, re
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

PAYLOAD_FIELDS = {
    "spend_and_activity": ["monthly_spend_chf", "monthly_tx_count", "median_ticket", "big_ticket_share", "weekend_share", "evening_share"],
    "channel_and_geography": ["ecom_share", "atm_share", "wallet_share", "foreign_physical_share", "foreign_online_share"],
    "what_they_buy": ["pct_spend_everyday", "pct_spend_dining", "pct_spend_travel", "retail_ecom_share", "share_LUX", "food_delivery_share", "n_recurring_merchants"],
    "credit_and_payment": ["min_payment_months_pct", "carried_balance_ratio", "tx_count_trend", "current_delinquency_level", "recency_days"],
    "context": ["tier_score", "limit_chf", "tenure_months", "avg_utilisation", "has_travel_insurance"],
}
TIER = {1: "CLASSIC", 2: "SILVER", 3: "GOLD", 4: "DIAMOND"}

# Product catalogue for next best action (invented for the POC). The LLM must pick an id from this list.
PRODUCTS = [
    {"id": "TIER_UP", "name": "Card upgrade to the next tier", "fit": "high spend or high limit, current tier below DIAMOND (CLASSIC > SILVER > GOLD > DIAMOND)"},
    {"id": "TRAVEL_INSURANCE", "name": "Travel insurance package", "fit": "frequent travel or foreign spend and has_travel_insurance is false"},
    {"id": "FX_OFFER", "name": "Low foreign-exchange fee offer", "fit": "high foreign spend"},
    {"id": "WALLET_CASHBACK", "name": "Mobile-wallet and online cashback", "fit": "high online or wallet share"},
    {"id": "DINING_REWARDS", "name": "Dining and grocery rewards", "fit": "high dining or everyday share"},
    {"id": "LUXURY_PROGRAM", "name": "Premium lifestyle and concierge programme", "fit": "high luxury share or very high spend"},
    {"id": "INSTALMENT_PLAN", "name": "Instalment plan for big purchases", "fit": "big-ticket purchases, no payment problems"},
    {"id": "CASH_TO_WALLET", "name": "Move cash use to mobile wallet", "fit": "high ATM share"},
    {"id": "LIMIT_REVIEW", "name": "Credit limit review", "fit": "high utilisation but good payment record"},
    {"id": "REPAYMENT_PLAN", "name": "Repayment plan or balance consolidation", "fit": "revolver (often pays only the minimum)"},
    {"id": "REACTIVATION", "name": "Reactivation bonus on next purchases", "fit": "declining or dormant usage"},
    {"id": "WELCOME_PACK", "name": "Welcome pack and usage tips", "fit": "new account"},
    {"id": "SERVICE_CONTACT", "name": "Supportive service contact (no sales offer)", "fit": "delinquent account"},
]
PRODUCT_NAME = {p["id"]: p["name"] for p in PRODUCTS}
NBA_RULES = """Next best action rules:
- Choose product_id only from the catalogue. Use "none" if nothing fits.
- Never offer something the customer already has (same tier, or insurance already active). has_travel_insurance null means unknown: then do not suggest insurance.
- If the account is delinquent (overlay Delinquent or current_delinquency_level >= 1), the only allowed product is SERVICE_CONTACT.
- Do not push credit products (TIER_UP, LIMIT_REVIEW, INSTALMENT_PLAN) to a revolver; prefer REPAYMENT_PLAN.
- The action is one short sentence a relationship manager could say. The reason cites the facts used."""

def _clean(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return None
    if isinstance(v, bool): return v
    if isinstance(v, (int,)): return int(v)
    try: return round(float(v), 3)
    except Exception: return v

def build_payload(row, segment_name, p_max, overlays=None, micro_options=None):
    """row: one row of df_features (a Series). Returns a JSON-able dict with computed facts only."""
    facts = {blk: {k: _clean(row.get(k)) for k in keys} for blk, keys in PAYLOAD_FIELDS.items()}
    facts["context"]["tier"] = TIER.get(int(row.get("tier_score", 0) or 0), "n/a")
    hti = facts["context"].get("has_travel_insurance")
    facts["context"]["has_travel_insurance"] = None if hti is None else bool(hti)   # None = column not available
    facts["top_merchants"] = [m for m in str(row.get("top_merchants", "")).split(", ") if m]
    facts["top_categories"] = [m for m in str(row.get("top_categories", "")).split(", ") if m]
    facts["top_foreign_countries"] = [m for m in str(row.get("top_countries", "")).split(", ") if m and m != "nan"]
    out = {"segment": segment_name, "segment_probability": round(float(p_max), 2), "overlays": overlays or [], "facts": facts}
    if micro_options: out["micro_segment_options"] = micro_options
    return out

SUMMARY_PROMPT = """You are an assistant for a Swiss credit-card analyst. Write a 3 to 4 sentence customer summary.
Use ONLY the JSON facts. No invented numbers, no age, gender or nationality. Mention the segment, what the customer buys and how, and any risk overlay.
Facts: {payload}"""

MICRO_NAME_PROMPT = """You name a sub-group inside a credit-card customer segment. Use only the facts below. Do not mention age, gender or names.

Segment: {segment} ({seg_accounts} accounts). Its main traits: {seg_traits}.
Sub-group {micro_id}: {accounts} accounts ({share:.0%} of the segment).
The other sub-group of this segment: {sibling}.
How this sub-group differs from the rest of its segment (in standard deviations; + means higher): {diffs}
Real values (this sub-group vs the whole segment): {real}
Split quality (silhouette): {quality}. Confidence: {confidence}.

Task: give a short label (2 to 4 words) and one sentence on how this sub-group behaves differently, using the real values.
- If confidence is "clear": the label is a normal name that fits inside the segment. If this is the larger group and its differences are mild, call it the core or typical group (for example "Core Travellers").
- If confidence is "weak": the two groups are only tendencies, not separate customer types. The label must start with "Leans" (for example "Leans towards travel abroad") and the sentence must say "tendency", not "type".
Never answer "unclear".
Return JSON {{"name": "max 4 words", "description": "one sentence"}}"
"""

ROUTE_PROMPT = """Assign this customer to exactly one micro-segment of "{segment}" or answer "unclear" when the facts do not support any option.
Options (name: description): {options}
Customer facts: {payload}
Return JSON {{"choice": "<option name or unclear>", "confidence": 0-1, "evidence": ["fact names used"]}}."""

ANALYSE_PROMPT = """You are an assistant for a Swiss credit-card analyst. Use ONLY the JSON facts below (synthetic data). No invented numbers, no age, gender or names.
Return JSON with exactly these keys:
- "summary": 3 to 4 sentences: the segment, what the customer buys and how, and any risk overlay.
- "micro_id": one id from micro_segment_options, or "unclear" if the facts do not clearly support one.
- "reason": one sentence saying why.
- "next_best_action": an object with "product_id" (an id from the catalogue, or "none"), "action" (one sentence) and "why" (one sentence using the facts).

Catalogue (id, name, fit): {catalog}
{rules}
Facts: {payload}"""

SEGMENT_ACTION_PROMPT = """You are an assistant for a Swiss credit-card product manager. Use ONLY the facts below (synthetic data). No invented numbers.
Segment: {segment}
Facts about the whole segment (medians, share of accounts with each risk flag, card tier mix): {facts}

Task: propose 2 or 3 next best actions for the whole segment (campaigns or offers), most important first.
Return JSON with one key "actions": a list of objects with "product_id" (an id from the catalogue), "action" (one sentence: what to do and for whom in the segment) and "why" (one sentence citing the facts).

Catalogue (id, name, fit): {catalog}
{rules}
Segment rule: a risk flag shared by many accounts (for example Revolver) can justify a service or repayment action, but never a sales offer to delinquent accounts."""

class LLMClient:
    def __init__(self):
        self.online = all(os.getenv(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"))
        self.client = None
        if self.online:
            self.client = OpenAI(base_url=os.environ["AZURE_OPENAI_ENDPOINT"], api_key=os.environ["AZURE_OPENAI_API_KEY"])
        else:
            print("LLMClient offline")

    def _chat(self, prompt, json_mode=False):
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = self.client.chat.completions.create(model=os.environ["AZURE_OPENAI_DEPLOYMENT"], messages=[{"role": "user", "content": prompt}], **kw)
        return r.choices[0].message.content
    # ---------- public functions
    def summarise(self, payload):
        if self.online:
            try: return self._chat(SUMMARY_PROMPT.format(payload=json.dumps(payload)))
            except Exception: raise
        return template_summary(payload)

    def name_micro(self, segment, fingerprint):
        if self.online:
            try: return json.loads(self._chat(MICRO_NAME_PROMPT.format(segment=segment, fingerprint=json.dumps(fingerprint)), True))
            except Exception: raise
        return template_micro_name(fingerprint)

    def name_micro_v2(self, segment, seg_accounts, seg_traits, micro_id, accounts, share, sibling, diffs, real, quality, confidence):
        if self.online:
            try: return json.loads(self._chat(MICRO_NAME_PROMPT.format(segment=segment, seg_accounts=seg_accounts, seg_traits=seg_traits, micro_id=micro_id, accounts=accounts, share=share, sibling=sibling, diffs=diffs, real=real, quality=quality, confidence=confidence), True))
            except Exception: raise
        return {"name": "unclear", "description": "Differs from its segment by: nothing strongly"}

    def analyse(self, payload, default_micro=None):
        """ONE call per customer: summary + sub-group + reason + next best action. Offline: template summary, statistical sub-group, no action."""
        ids = [o["id"] for o in payload.get("micro_segment_options", [])]
        if self.online:
            try:
                res = json.loads(self._chat(ANALYSE_PROMPT.format(payload=json.dumps(payload), catalog=json.dumps(PRODUCTS), rules=NBA_RULES), True))
                if res.get("summary"):
                    return {"summary": res["summary"], "micro_id": res.get("micro_id") if res.get("micro_id") in ids + ["unclear"] else "unclear",
                            "reason": res.get("reason", ""), "action": _clean_action(res.get("next_best_action"))}
            except Exception: raise
        return {"summary": template_summary(payload), "micro_id": default_micro or "unclear", "reason": "offline: statistical sub-group",
                "action": _clean_action(None, "offline: no LLM")}

    def segment_actions(self, segment, facts):
        """ONE call per segment: 2 to 3 next best actions for the whole segment. Offline: empty list."""
        if not self.online: return []
        res = json.loads(self._chat(SEGMENT_ACTION_PROMPT.format(segment=segment, facts=json.dumps(facts), catalog=json.dumps(PRODUCTS), rules=NBA_RULES), True))
        out = [_clean_action(a) for a in res.get("actions", [])]
        return [a for a in out if a["product_id"] != "none"][:3]

    def route(self, segment, options, payload, default_choice=None):
        names = [o["name"] for o in options]
        if self.online:
            try:
                res = json.loads(self._chat(ROUTE_PROMPT.format(segment=segment, options=json.dumps(options), payload=json.dumps(payload)), True))
                if res.get("choice") in names + ["unclear"]: return res          # validation: only allowed answers
            except Exception: raise
        return {"choice": default_choice or "unclear", "confidence": None, "evidence": ["offline: statistical sub-group"]}

def _clean_action(a, why=""):
    """Keep only a product id from the catalogue; anything else becomes 'none'."""
    a = a if isinstance(a, dict) else {}
    pid = a.get("product_id") if a.get("product_id") in PRODUCT_NAME else "none"
    return {"product_id": pid, "name": PRODUCT_NAME.get(pid, "No action"), "action": a.get("action", "") if pid != "none" else "", "why": a.get("why", why) if pid != "none" else (a.get("why") or why)}

def _pct(x): return "n/a" if x is None else f"{x:.0%}"

def template_summary(p):
    f = p["facts"]; sa, ch, wb, cr, cx = f["spend_and_activity"], f["channel_and_geography"], f["what_they_buy"], f["credit_and_payment"], f["context"]
    s1 = f"This {cx['tier'].title()} card account belongs to the segment '{p['segment']}' (probability {p['segment_probability']:.0%}) and spends about CHF {sa['monthly_spend_chf']:,.0f} per month in roughly {sa['monthly_tx_count']:.0f} purchases, with a median ticket of CHF {sa['median_ticket']:,.0f}."
    top = ", ".join(f["top_categories"][:3]) or "mixed categories"; mer = ", ".join(f["top_merchants"][:3])
    s2 = f"Spending is led by {top}" + (f", mostly at {mer}" if mer else "") + f"; {_pct(ch['ecom_share'])} of purchases are online and {_pct(ch['foreign_physical_share'])} are made abroad in person" + (f" (mainly {', '.join(f['top_foreign_countries'])})." if f["top_foreign_countries"] else ".")
    s3 = f"Weekend share is {_pct(sa['weekend_share'])}" + (f" and {wb['n_recurring_merchants']} recurring payments were detected." if wb["n_recurring_merchants"] else ".")
    ov = p["overlays"]; s4 = ("Risk and trend flags: " + ", ".join(ov) + ".") if ov else "No risk or trend flag is active."
    return " ".join([s1, s2, s3, s4])

PHRASE = {"weekend_share": ("weekend-heavy", "weekday"), "evening_share": ("evening", "daytime"), "big_ticket_share": ("big-ticket", "small-ticket"), "median_ticket": ("high ticket", "low ticket"),
          "food_delivery_share": ("food-delivery", "no delivery"), "n_recurring_merchants": ("subscription-heavy", "few subscriptions"), "ecom_share": ("online", "in-store"), "wallet_share": ("mobile wallet", "card only"),
          "foreign_physical_share": ("abroad", "domestic"), "foreign_online_share": ("foreign online", "domestic online"), "atm_share": ("cash", "cashless"), "pct_spend_travel": ("travel", "no travel"),
          "pct_spend_dining": ("dining", "little dining"), "pct_spend_everyday": ("everyday", "non-essentials"), "retail_ecom_share": ("shopping", "no shopping"), "share_LUX": ("luxury", "no luxury"),
          "monthly_spend_chf": ("high spend", "low spend"), "monthly_tx_count": ("frequent", "occasional")}

def template_micro_name(fp):
    pos = [PHRASE[k][0] for k, v in sorted(fp.items(), key=lambda kv: -kv[1]) if v > 0.15 and k in PHRASE][:2]
    neg = [PHRASE[k][1] for k, v in sorted(fp.items(), key=lambda kv: kv[1]) if v < -0.15 and k in PHRASE][:1]
    name = " ".join(w.title() for w in (pos + neg)) or "Typical"; return {"name": name, "description": "Differs from its segment by: " + (", ".join(pos + neg) or "nothing strongly")}

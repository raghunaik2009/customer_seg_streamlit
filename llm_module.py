"""LLM helpers for the segmentation POC.

* Builds a small, computed fact payload per customer (no names, no age, no raw transactions).
* Calls Azure OpenAI / Azure AI Foundry when AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT are set.
* Otherwise uses a deterministic offline template, so the demo never breaks.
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
    "context": ["tier_score", "limit_chf", "tenure_months"],
}
TIER = {1: "CLASSIC", 2: "SILVER", 3: "GOLD", 4: "DIAMOND"}

def _clean(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return None
    if isinstance(v, (int,)): return int(v)
    try: return round(float(v), 3)
    except Exception: return v

def build_payload(row, segment_name, p_max, overlays=None, micro_options=None):
    """row: one row of df_features (a Series). Returns a JSON-able dict with computed facts only."""
    facts = {blk: {k: _clean(row.get(k)) for k in keys} for blk, keys in PAYLOAD_FIELDS.items()}
    facts["context"]["tier"] = TIER.get(int(row.get("tier_score", 0) or 0), "n/a")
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
Facts: {payload}"""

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
        """ONE call per customer: summary + sub-group + reason. Offline: template summary and the statistical sub-group."""
        ids = [o["id"] for o in payload.get("micro_segment_options", [])]
        if self.online:
            try:
                res = json.loads(self._chat(ANALYSE_PROMPT.format(payload=json.dumps(payload)), True))
                print("**********LLM analyse result:", res)
                if res.get("summary"): return {"summary": res["summary"], "micro_id": res.get("micro_id") if res.get("micro_id") in ids + ["unclear"] else "unclear", "reason": res.get("reason", "")}
            except Exception: raise
        return {"summary": template_summary(payload), "micro_id": default_micro or "unclear", "reason": "offline: statistical sub-group"}
    
    def route(self, segment, options, payload, default_choice=None):
        names = [o["name"] for o in options]
        if self.online:
            try:
                res = json.loads(self._chat(ROUTE_PROMPT.format(segment=segment, options=json.dumps(options), payload=json.dumps(payload)), True))
                if res.get("choice") in names + ["unclear"]: return res          # validation: only allowed answers
            except Exception: raise
        return {"choice": default_choice or "unclear", "confidence": None, "evidence": ["offline: statistical sub-group"]}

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

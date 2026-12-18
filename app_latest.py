"""Streamlit app: Customer segmentation explorer (synthetic data only).
Run:  pip install -r requirements.txt  &&  streamlit run app.py
Optional Azure OpenAI: set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from llm_module_latest import LLMClient, build_payload, TIER

D = Path(__file__).parent / "data"
st.set_page_config(page_title="Card segmentation explorer", layout="wide")

@st.cache_data
def load():
    df_seg = pd.read_parquet(D / "df_segments.parquet"); df_feat = pd.read_parquet(D / "df_features.parquet")
    df_share = pd.read_parquet(D / "df_category_share.parquet"); df_gname = pd.read_parquet(D / "df_group_names.parquet").group_name
    df_prof = pd.read_csv(D / "df_profile_percentiles.csv", index_col=0); df_med = pd.read_csv(D / "df_profile_medians.csv", index_col=0)
    df_micro = pd.read_csv(D / "df_micro_segments.csv"); df_mp = pd.read_csv(D / "df_micro_percentiles.csv", index_col=0) if (D / "df_micro_percentiles.csv").exists() else None
    return df_seg, df_feat, df_share, df_gname, df_prof, df_med, df_micro, df_mp, json.load(open(D / "meta.json"))
df_seg, df_feat, df_share, df_gname, df_prof, df_med, df_micro, df_mp, meta = load()
NAMES = meta["names"]; OVERLAYS = ["Revolver", "Declining", "Delinquent", "Dormant (>60 days)", "New (<=6 cycles)"]
df_ok = df_seg[df_seg.segment_id != "-"]

def radar_fig(rows, cols, title=""):
    f = go.Figure()
    for name, vals in rows:
        f.add_trace(go.Scatterpolar(r=list(vals) + [vals[0]], theta=[c.replace("_", " ") for c in cols] + [cols[0].replace("_", " ")], fill="toself", name=name, opacity=.55))
    f.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickvals=[.25, .5, .75], showticklabels=False)), title=title, height=430, margin=dict(t=60, b=20, l=40, r=40)); return f

page = st.sidebar.radio("Page", ["Overview", "Segment explorer", "Customer 360", "Micro-segments", "Method"])
st.sidebar.caption("Synthetic data only. No real customer data."); llm = LLMClient(); st.sidebar.write("LLM:", "Azure OpenAI" if llm.online else "offline template")

@st.cache_data(show_spinner="Analysing customer...")
def analyse_account(acc):
    """One LLM call per account (cached): summary, sub-group, reason and next best action."""
    r = df_ok.loc[acc]; flags = [o for o in OVERLAYS if r[o]]
    opts = [{"id": x.micro_id, "name": x.name, "description": x.description} for x in df_micro[df_micro.segment_id == r.segment_id].itertuples()]
    return llm.analyse(build_payload(df_feat.loc[acc], r.segment_name, r.p_max, flags, opts), r.get("micro_id"))

@st.cache_data(show_spinner="Thinking about this segment...")
def segment_actions(sid):
    """One LLM call per segment (cached): 2 to 3 next best actions from computed segment facts."""
    sub = df_ok[df_ok.segment_id == sid]; ft = df_feat.loc[sub.index]
    facts = {"accounts": len(sub), "typical_account_median": df_med.loc[sid].round(2).to_dict(), "share_with_risk_flag": sub[OVERLAYS].mean().round(2).to_dict(),
             "card_tier_mix": ft.tier_score.map(TIER).value_counts(normalize=True).round(2).to_dict()}
    if "has_travel_insurance" in ft: facts["share_with_travel_insurance"] = round(float(ft.has_travel_insurance.mean()), 2)
    return llm.segment_actions(NAMES[sid], facts)

if page == "Overview":
    st.title("Credit-card customer segments")
    c = st.columns(4); c[0].metric("Accounts", f"{len(df_seg):,}"); c[1].metric("Segmented", f"{len(df_ok):,}"); c[2].metric("Segments", len(NAMES)); c[3].metric("Mean confidence", f"{df_ok.p_max.mean():.0%}")
    sz = df_ok.groupby("segment_name").size().rename("accounts").reset_index(); l, r = st.columns([1, 1.4])
    l.plotly_chart(px.bar(sz.sort_values("accounts"), x="accounts", y="segment_name", orientation="h", title="Accounts per segment"), width="stretch")
    r.plotly_chart(radar_fig([(NAMES[s], df_prof.loc[s].values) for s in NAMES], list(df_prof.columns), "Segment fingerprints (percentile in portfolio)"), width="stretch")
    ov = df_ok.groupby("segment_name")[OVERLAYS].mean().T; st.plotly_chart(px.imshow(ov, text_auto=".0%", aspect="auto", color_continuous_scale="OrRd", title="Risk and trend overlays by segment"), width="stretch")

elif page == "Segment explorer":
    sid = st.selectbox("Segment", list(NAMES), format_func=lambda s: f"{s}  {NAMES[s]}"); sub = df_ok[df_ok.segment_id == sid]
    st.header(NAMES[sid]); st.write(f"{len(sub):,} accounts ({len(sub)/len(df_ok):.0%}); average confidence {sub.p_max.mean():.0%}")
    l, r = st.columns(2); l.plotly_chart(radar_fig([(NAMES[sid], df_prof.loc[sid].values)], list(df_prof.columns)), width="stretch")
    r.subheader("Typical account (median)"); r.dataframe(df_med.loc[sid].round(2).rename("median"))
    st.subheader("Next best actions for this segment")
    acts = segment_actions(sid)
    if not acts: st.info("No actions: the LLM is not configured.")
    for a in acts: st.write(f"**{a['name']}**: {a['action']}"); st.caption(f"Why: {a['why']}")
    st.subheader("Overlays"); st.dataframe(sub[OVERLAYS].mean().rename("share").to_frame().style.format("{:.0%}"))
    st.subheader("Top merchants in this segment"); st.write(", ".join(sub.top_merchants.str.split(", ").explode().value_counts().head(12).index))

elif page == "Customer 360":
    sid = st.selectbox("Segment filter", ["all"] + list(NAMES)); pool = df_ok if sid == "all" else df_ok[df_ok.segment_id == sid]
    acc = st.selectbox("Account", pool.index[:500].tolist() if len(pool) > 500 else pool.index.tolist()); row = df_ok.loc[acc]; f = df_feat.loc[acc]
    st.header(f"Account {acc}"); c = st.columns(3); c[0].metric("Segment", row.segment_name); c[1].metric("Confidence", f"{row.p_max:.0%}"); c[2].metric("Second most likely", f"{NAMES[row.second_segment]} ({row.p_second:.0%})")
    flags = [o for o in OVERLAYS if row[o]]; st.write("**Flags:** " + (", ".join(flags) if flags else "none"))
    l, r = st.columns(2)
    pr = pd.Series({NAMES[s]: row[f"p_{s}"] for s in NAMES}); l.plotly_chart(px.bar(pr, orientation="h", title="Membership probability").update_layout(showlegend=False), width="stretch")
    r.subheader("Why this segment?"); r.write(row.why_segment); r.caption("SHAP drivers of a surrogate model; percentile = rank in the portfolio.")
    res = analyse_account(acc); nm = dict(zip(df_micro.micro_id, df_micro.name)); st.subheader("Customer analysis")
    st.write(f"**Sub-group:** {nm.get(row.micro_id, 'n/a')} (statistics) / {nm.get(res['micro_id'], res['micro_id'])} (LLM)  |  **Reason:** {res['reason']}"); st.write(res["summary"])
    act = res["action"]; st.subheader("Next best action")
    if act["product_id"] == "none": st.write("No action recommended." + (f" {act['why']}" if act["why"] else ""))
    else: st.success(f"**{act['name']}**: {act['action']}"); st.caption(f"Why: {act['why']}")
    cat = pd.DataFrame({"this account": df_share.loc[acc], "segment average": df_share.loc[df_ok.index[df_ok.segment_id == row.segment_id]].mean()}); cat.index = [df_gname.get(i, i) for i in cat.index]
    st.plotly_chart(px.bar(cat[cat.max(axis=1) > .01].reset_index().melt("index"), x="index", y="value", color="variable", barmode="group", title="Spend share by category: account vs segment average"), width="stretch")
    st.write("**Top merchants:**", f.top_merchants, " | **Top categories:**", f.top_categories)

elif page == "Micro-segments":
    sid = st.selectbox("Segment", list(NAMES), format_func=lambda s: f"{s}  {NAMES[s]}"); ms = df_micro[df_micro.segment_id == sid]
    st.header(f"Micro-segments of {NAMES[sid]}"); st.caption("Sub-groups found by statistics; names and descriptions written by the LLM (or the offline template) from the distinguishing facts.")
    if df_mp is not None: st.plotly_chart(radar_fig([(f"{r.micro_id} {r['name']}", df_mp.loc[r.micro_id].values) for _, r in ms.iterrows()], list(df_mp.columns)), width="stretch")
    st.dataframe(ms[["micro_id", "name", "description", "accounts"]], hide_index=True)

else:
    st.header("Method in one page")
    st.markdown("""* **Data:** synthetic card data (customers, accounts, cards, statements, transactions). Channel is derived (blank terminal = e-commerce).
* **Features:** 16 clustering features (spend, channel, geography, category mix), 5 overlay rules (revolver, declining, delinquent, dormant, new), context and text facts for the LLM.
* **Model:** PCA, then **{model}** with **{k} clusters**. Five candidates (K-Means and four GMM variants, k = 3 to 10) were compared on silhouette, BIC, held-out likelihood and stability; a written rule in notebook 2 compared them, and the team fixed the number of segments at the six personas of the brief. We need a probability per account, so the final model is a GMM.
* **Explainability:** random-forest surrogate and SHAP give the reasons per account.
* **Micro-segments:** local GMM per segment, named by an LLM from computed facts; the LLM never sees names, age, gender or raw transactions.
* **Next best action:** the LLM chooses from a fixed product catalogue using computed facts; it cannot invent products, and delinquent accounts only get a service contact. Actions are suggestions for a person to review.
* **Limits:** silhouette is low (segments overlap), so probabilities are shown; micro-segments are refinements, not proven personas; the product catalogue is invented for the POC.""".replace("{model}", str(meta.get("model", "GMM"))).replace("{k}", str(meta.get("k", ""))))

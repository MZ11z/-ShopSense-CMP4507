"""ShopSense Streamlit demonstration.

Run (from D:\\ShopSense-CMP4507):
  .venv\\Scripts\\python.exe -m streamlit run app.py

The live search uses full-catalog rank fusion. Offline nDCG numbers displayed
below are from the judged-candidate evaluation protocol and MUST NOT be
represented as full-catalog search-quality estimates.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from shopsense_core import ROOT, METRICS, FIGURES, ShopSenseSearch
from shopsense_spellcheck import CatalogSpellingCorrector

st.set_page_config(
    page_title="ShopSense | Entity-Aware Product Search",
    page_icon="🔎",
    layout="wide",
)

st.markdown("""
<style>
/* SHOP_SENSE_VISUAL_V2 – presentation-ready visual refresh */
:root {
    --ss-surface: #111b2b;
    --ss-surface-2: #142238;
    --ss-border: rgba(163, 186, 217, .14);
    --ss-text: #eff5ff;
    --ss-muted: #9fb1cd;
    --ss-accent: #ff637f;
    --ss-accent-2: #43d9c0;
}
html { scroll-behavior: smooth; }
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 83% -14%, rgba(45, 86, 146, .15), transparent 36%),
        radial-gradient(ellipse at 0% 25%, rgba(28, 110, 128, .09), transparent 33%),
        #0a101b;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1480px; padding-top: 1.15rem; padding-bottom: 4rem; }

/* Hero: a complete product identity, without extra image assets. */
.ss-hero {
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 28px;
    overflow: hidden;
    border: 1px solid rgba(115, 158, 218, .24);
    border-radius: 24px;
    padding: 30px 35px;
    margin: 5px 0 25px;
    background: linear-gradient(110deg, #14233b 0%, #12283b 60%, #123c42 100%);
    box-shadow: 0 20px 60px rgba(0, 0, 0, .22);
}
.ss-hero::after {
    content: "";
    position: absolute;
    width: 430px;
    height: 430px;
    top: -310px;
    right: -70px;
    border-radius: 100%;
    background: radial-gradient(circle, rgba(67, 217, 192, .19), transparent 72%);
    pointer-events: none;
}
.ss-hero-main, .ss-hero-aside { position: relative; z-index: 1; }
.ss-eyebrow {
    color: #90eadc;
    font-weight: 750;
    letter-spacing: 1.8px;
    font-size: .69rem;
    text-transform: uppercase;
    margin-bottom: 9px;
}
.ss-dot { color: #61e4c6; font-size: 1rem; margin-right: 7px; }
.ss-hero h1 {
    color: #f6faff;
    font-size: clamp(2.25rem, 3.5vw, 3.3rem);
    font-weight: 820;
    line-height: 1.14;
    margin: 0;
    letter-spacing: -1.8px;
}
.ss-hero h1 span { color: #5ae2cd; }
.ss-subtitle { color: #b7cae4; font-size: .94rem; margin: 11px 0 19px; max-width: 670px; line-height: 1.6; }
.ss-chips { display: flex; flex-wrap: wrap; gap: 7px; }
.ss-chip {
    display: inline-flex;
    align-items: center;
    background: rgba(227, 238, 255, .065);
    color: #dbe9fb;
    border: 1px solid rgba(199, 223, 250, .12);
    padding: 6px 11px;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 650;
    letter-spacing: .1px;
}
.ss-hero-aside { text-align: right; display: flex; gap: 24px; flex-shrink: 0; }
.ss-hero-kpi { min-width: 90px; }
.ss-hero-value { display: block; color: #f5f9ff; font-size: 2.05rem; font-weight: 820; letter-spacing: -.8px; line-height: 1.1; }
.ss-hero-label { color: #99b7cc; font-size: .72rem; line-height: 1.4; margin-top: 6px; }

/* Sidebar controls and text readability. */
[data-testid="stSidebar"] {
    background: #0e1726;
    border-right: 1px solid rgba(158, 181, 212, .11);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color: #e9f4ff; font-weight: 780; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #a3b2c6; }

/* Navigation, KPI cards and form elements. */
.stTabs [data-baseweb="tab-list"] {
    display: flex;
    gap: 9px;
    padding: 7px;
    margin-bottom: 17px;
    border: 1px solid var(--ss-border);
    border-radius: 17px;
    background: rgba(18, 31, 49, .84);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 10px 15px;
    font-size: .91rem;
    font-weight: 650;
    color: #b5c4db;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(105deg, rgba(76, 132, 182, .29), rgba(54, 143, 136, .21));
    color: #f5fdff;
    box-shadow: inset 0 0 0 1px rgba(90, 226, 205, .22);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { background: transparent; }
[data-testid="stMetric"] {
    border: 1px solid var(--ss-border);
    border-radius: 17px;
    background: linear-gradient(140deg, #152238, #101b2d);
    padding: 18px 20px 16px;
    min-height: 116px;
    box-shadow: 0 6px 22px rgba(0, 0, 0, .12);
}
[data-testid="stMetricLabel"] p { color: #adbed7 !important; font-weight: 650; }
[data-testid="stMetricValue"] { color: #f4fbff !important; font-weight: 790; letter-spacing: -.6px; }
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background: linear-gradient(100deg, #f04c73, #d94064);
    border: 1px solid rgba(255, 170, 193, .33);
    border-radius: 12px;
    color: white;
    font-weight: 750;
    min-height: 47px;
    box-shadow: 0 8px 25px rgba(232, 64, 102, .12);
    transition: filter .18s ease, transform .18s ease;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
    filter: brightness(1.1);
    transform: translateY(-1px);
}
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border-radius: 12px;
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--ss-border);
    border-radius: 15px;
    overflow: hidden;
    background: #101a2b;
}
[data-testid="stExpander"] {
    border-radius: 14px;
    border: 1px solid var(--ss-border);
    background: rgba(18, 29, 45, .45);
    overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 13px; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 { letter-spacing: -.4px; }

@media (max-width: 850px) {
    .ss-hero { flex-direction: column; align-items: flex-start; padding: 24px; }
    .ss-hero-aside { text-align: left; gap: 40px; }
    .stTabs [data-baseweb="tab-list"] { overflow-x: auto; }
    .stTabs [data-baseweb="tab"] { white-space: nowrap; }
}
@media (prefers-reduced-motion: reduce) {
    .stButton > button[kind="primary"] { transition: none; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<section class="ss-hero" aria-label="ShopSense research application">
    <div class="ss-hero-main">
        <div class="ss-eyebrow"><span class="ss-dot">●</span> BAU · CMP4507 TEXT MINING LAB</div>
        <h1>Shop<span>Sense</span><span style="font-weight:400;color:#a7b9d1">.</span></h1>
        <p class="ss-subtitle">A research-driven product search experience — compare lexical, semantic and hybrid rankings across the WANDS catalog.</p>
        <div class="ss-chips">
            <span class="ss-chip">BM25 · Lexical</span>
            <span class="ss-chip">BGE · Semantic</span>
            <span class="ss-chip">Hybrid RRF</span>
            <span class="ss-chip">Optional Spell Correction</span>
        </div>
    </div>
    <div class="ss-hero-aside" aria-label="Dataset summary">
        <div class="ss-hero-kpi"><span class="ss-hero-value">42,994</span><div class="ss-hero-label">Catalog products</div></div>
        <div class="ss-hero-kpi"><span class="ss-hero-value">03</span><div class="ss-hero-label">Search methods</div></div>
    </div>
</section>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading saved ShopSense models and embeddings from D: ...")
def get_engine() -> ShopSenseSearch:
    return ShopSenseSearch()


@st.cache_resource(show_spinner="Building spelling vocabulary from WANDS titles on D: ...")
def get_spellchecker() -> CatalogSpellingCorrector:
    return CatalogSpellingCorrector(ROOT / "data" / "raw" / "product.csv")


@st.cache_data(show_spinner=False)
def load_model_summary(path: str) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        return pd.DataFrame()
    return pd.read_csv(file)


def read_validation_models() -> pd.DataFrame:
    models = {}
    for name in [
        "hybrid_rrf_validation_summary.csv",
        "bm25_entity_validation_summary.csv",
        "bge_entity_validation_summary.csv",
        "ltr_validation_summary.csv",
    ]:
        df = load_model_summary(str(METRICS / name))
        if {"Model", "nDCG@10", "MRR@10", "Recall@10"}.issubset(df.columns):
            for _, row in df.iterrows():
                models[str(row["Model"])] = {
                    "Model": str(row["Model"]),
                    "nDCG@10": float(row["nDCG@10"]),
                    "MRR@10": float(row["MRR@10"]),
                    "Recall@10": float(row["Recall@10"]),
                }
    return pd.DataFrame(models.values()).sort_values("nDCG@10", ascending=False) if models else pd.DataFrame()


with st.sidebar:
    st.subheader("Search settings")
    method = st.radio("Retrieval system", ["Hybrid RRF", "BGE", "BM25"], index=0)
    top_k = st.slider("Show top products", min_value=3, max_value=20, value=10)
    spelling_enabled = st.toggle(
        "Query Spelling Correction (experimental)", value=False,
        help="OFF: original query. ON: conservatively correct misspelled English words using WANDS product vocabulary. Numerical constraints are not changed.",
    )
    st.caption("Compare OFF vs ON with the same query and retrieval method.")
    st.divider()
    st.caption("WANDS: 42,994 home-product listings · 480 original search queries")
    st.caption("Models load from the project's saved artifacts on D:; no retraining.")
    st.info("This application ranks the entire catalog. Offline evaluation charts use only human-judged candidate pools.")

search_tab, eval_tab, entity_tab, methods_tab = st.tabs([
    "🛒 Live Product Search", "📊 Results & Figures",
    "🧩 Query Understanding", "📚 Methodology & Limitations",
])

with search_tab:
    st.subheader("Search the full WANDS product catalog")
    examples = [
        "outdoor patio furniture",
        "outdoor patio furniture cover",
        "black leather office chair",
        "round wooden dining table",
        "comfortable couch",
        "stainless steel kitchen strainer",
        "beds that have leds",
        "blak lether ofice chiar",
        "small 2 seater patio sofa",
        "large 7 piece outdoor dining set",
        "46 inch closet door",
        "7 qt slow cooker",
        "twin bed frame",
        "queen bed frame",
    ]
    sample = st.selectbox("Example searches", ["Custom query"] + examples)
    default_query = sample if sample != "Custom query" else "outdoor patio furniture"
    query = st.text_input("Your search", value=default_query, key="shop_query")
    triggered = st.button("Search products", type="primary", use_container_width=True)
    if triggered:
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                with st.spinner("Scoring 42,994 products ..."):
                    engine = get_engine()
                    from time import perf_counter
                    spelling_start = perf_counter()
                    effective_query = query
                    corrections = []
                    if spelling_enabled:
                        effective_query, corrections = get_spellchecker().correct(query)
                    result, entities, elapsed = engine.search(effective_query, method=method, top_k=top_k)
                    if spelling_enabled:
                        elapsed = 1000 * (perf_counter() - spelling_start)
                st.session_state["last_search_result"] = result
                st.session_state["last_search_info"] = (
                    query, effective_query, method, elapsed, entities,
                    spelling_enabled, corrections,
                )
            except Exception as ex:
                st.error(f"Search could not run: {type(ex).__name__}: {ex}")
                st.stop()

    if "last_search_result" in st.session_state:
        result = st.session_state["last_search_result"]
        info = st.session_state["last_search_info"]
        if len(info) == 4:  # Prior Streamlit session before installing the toggle
            q, chosen, elapsed, extracted = info
            effective_q, spell_used, fixes = q, False, []
        else:
            q, effective_q, chosen, elapsed, extracted, spell_used, fixes = info
        a, b, c = st.columns(3)
        a.metric("Search method", chosen)
        b.metric("Returned products", len(result))
        c.metric("Query time", f"{elapsed:.0f} ms")
        st.caption(f"Original query: **{q}** · Correction: **{'ON' if spell_used else 'OFF'}**")
        if spell_used and fixes:
            st.success(f"Corrected query: **{effective_q}**  |  " + ", ".join(fixes))
        elif spell_used:
            st.caption(f"No high-confidence corrections suggested. Searched: **{effective_q}**")
        else:
            st.caption(f"Searched unchanged: **{effective_q}**")
        # Keep the RRF score for ranking internally, but do not display it.
        shown = result[["Rank", "product_name", "product_class", "BM25", "BGE"]].copy()
        shown[["BM25", "BGE"]] = shown[["BM25", "BGE"]].round(4)
        shown = shown.rename(columns={
            "product_name": "Product", "product_class": "Category"})
        if chosen == "Hybrid RRF":
            st.caption("Products ranked by Hybrid RRF; the fusion score is hidden for clarity.")
        st.dataframe(shown, hide_index=True, width="stretch")
        csv = result.to_csv(index=False).encode("utf-8-sig")
        st.download_button("Download this search as CSV", csv, file_name="shopsense_live_search.csv", mime="text/csv")
        with st.expander("Read product descriptions"):
            for _, product in result.head(10).iterrows():
                st.markdown(f"**#{int(product['Rank'])} · {product['product_name']}**")
                st.write(product["product_description"][:500] or "No description provided in WANDS.")
                st.divider()
        st.info("WANDS product data does not provide image URLs in the source files used here. The visuals on the next tab are REAL evaluation plots, not fabricated product photos.")
    else:
        st.write("Enter a search query and select **Search products** to begin.")

with eval_tab:
    st.subheader("Research results — genuine saved metrics")
    st.caption("Validation was used during development. The held-out test is separate and should be run only after freezing model choices.")
    val_df = read_validation_models()
    if len(val_df):
        st.markdown("### Validation comparison · judged candidate pools")
        st.dataframe(val_df.round(5), hide_index=True, width="stretch")
    for label, filename in [
        ("Validation model comparison", "validation_model_comparison.png"),
        ("Final held-out test comparison", "final_test_model_comparison.png"),
        ("Test improvements / regressions", "final_test_query_differences.png"),
        ("Test hybrid vs BGE scatter", "final_test_hybrid_vs_bge_scatter.png"),
    ]:
        path = FIGURES / filename
        if path.exists():
            st.markdown(f"### {label}")
            st.image(str(path), width="stretch")
            st.download_button(
                f"Save {label} (PNG)",
                data=path.read_bytes(),
                file_name=filename,
                mime="image/png",
                key=filename,
            )
    test_df = load_model_summary(str(METRICS / "final_test_summary.csv"))
    if len(test_df):
        st.markdown("### Held-out test · frozen BM25, BGE, Hybrid")
        st.dataframe(test_df.round(5), hide_index=True, width="stretch")
        st.caption("Test results measure ranking within per-query human-judged candidates, not unrestricted full-catalog relevance.")
    else:
        st.warning("Final test outputs are not yet present. Run `python final_test_evaluation.py` once, then refresh.")
    cases = load_model_summary(str(METRICS / "final_test_query_case_studies.csv"))
    if len(cases):
        st.markdown("### Real query-level examples")
        st.dataframe(cases.round(4), hide_index=True, width="stretch")

with entity_tab:
    st.subheader("Rule-based entity & attribute extraction")
    st.write("Shows the query constraints discovered by our saved product-attribute lexicons. This is a rule-based prototype, **not a trained NER model**.")
    entity_query = st.text_input("Inspect query", "round black wooden dining table", key="entity_query")
    if st.button("Extract attributes"):
        try:
            engine = get_engine()
            from shopsense_core import extract_query_entities
            extraction = extract_query_entities(entity_query, engine.lexicon)
            if extraction:
                st.json(extraction)
            else:
                st.warning("Saved entity lexicon not found. Check data/processed/entity_lexicon_v1.json.")
        except Exception as ex:
            st.error(str(ex))
    st.caption("Entity-aware reranking was evaluated separately. It was NOT assumed to improve every query.")

with methods_tab:
    st.subheader("How ShopSense works")
    st.markdown("""
    **1. Preprocessing:** normalize search queries and product descriptions. An optional catalog-vocabulary spelling corrector can be switched ON/OFF for live demonstrations. It is NOT included in the saved baseline metrics.

    **2. Lexical retrieval:** saved tuned BM25 index scores exact terms.

    **3. Semantic retrieval:** BAAI/bge-base-en-v1.5 encodes the query; cosine-like dot products use previously normalized 768-d product embeddings.

    **4. Fusion:** Reciprocal Rank Fusion (RRF, k=60) combines ranks from both systems. The **live app uses full-catalog ranks**.

    **5. Entity extraction:** rule-based product type, color, material, shape, size, features and accessory flags; a separate experimental reranker was evaluated.

    **6. Evaluation:** relevance labels 0 = Irrelevant, 1 = Partial, 2 = Exact. The primary metric is mean nDCG@10 with gains (0,1,3); also MRR@10 and Recall@10.
    """)
    st.warning("**Important limitation:** WANDS judgments are sparse. Offline metrics rank only judged candidates; a full-catalog search may return many unjudged items. Unjudged does NOT mean irrelevant. The best validation nDCG cannot be presented as an unbiased full-catalog metric.")
    st.caption("BAU CMP4507 Text Mining · ShopSense research demonstration · code and datasets remain on D:")

"""Page 5: Financial Reporting (on-screen report + CSV / PDF / Markdown export)."""
from __future__ import annotations

import streamlit as st

from src.pipeline import Analysis
from src.reporting import (
    build_pdf, df_to_csv_bytes, export_tables_zip, make_figures, report_to_markdown, summary_table_formatted,
)

from .components import page_header


@st.cache_data(show_spinner="Building PDF report...", max_entries=8)
def _pdf_bytes(key: str, _a: Analysis) -> bytes:  # ``key`` identifies the analysis; ``_a`` is not hashed
    title = f"Valuation Report: {_a.result.inputs.company}"
    figs = make_figures(_a.result, _a.mc, _a.stats, _a.wacc_g)
    return build_pdf(title, _a.report(), figs)


def render(a: Analysis, cache_key: str) -> None:
    inp = a.result.inputs
    page_header("Financial Reporting", "A single report combining assumptions, DCF results, Monte Carlo findings, sensitivities, risks and limitations. Export it or the underlying data below.")

    title = f"Valuation Report: {inp.company} ({inp.ticker})"
    sections = a.report()
    safe = inp.ticker.lower() or "company"

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Download PDF report", _pdf_bytes(cache_key, a), file_name=f"{safe}_valuation_report.pdf",
                       mime="application/pdf", width="stretch")
    c2.download_button("Download Markdown", report_to_markdown(title, sections), file_name=f"{safe}_valuation_report.md",
                       mime="text/markdown", width="stretch")
    c3.download_button("Download summary CSV", df_to_csv_bytes(summary_table_formatted(a.result, a.stats)),
                       file_name=f"{safe}_valuation_summary.csv", mime="text/csv", width="stretch")
    c4.download_button("Download all data (ZIP of CSVs)", export_tables_zip(a.export_tables()),
                       file_name=f"{safe}_valuation_data.zip", mime="application/zip", width="stretch")
    st.divider()

    for s in sections:
        st.markdown(f"## {s.title}")
        for p in s.paragraphs:
            st.markdown(p)
        for b in s.bullets:
            st.markdown(f"- {b}")
        for cap, df in s.tables:
            st.markdown(f"**{cap}**")
            st.dataframe(df, hide_index=True, width="stretch", height=35 * (len(df) + 1) + 3)

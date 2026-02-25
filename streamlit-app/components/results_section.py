"""
Results display component for answer and paper references.
"""
import streamlit as st

from utils.api_client import QueryResponse


def render_results_section(response: QueryResponse | None = None) -> None:
    """Render the results section with retrieved document chunks."""
    st.header("Results")

    if not st.session_state.get("query_submitted", False):
        st.info("Submit a query above to see results here.")
        return

    if response is None or not isinstance(response, dict):
        st.warning("No response available. Please submit a query.")
        return

    st.subheader("Answer")
    st.write(response.get("response", "No response."))

    st.divider()
    st.subheader("Citations")
    citations = response.get("citations", [])
    if not isinstance(citations, list):
        citations = []
    if not citations:
        st.info("No relevant papers found.")
    else:
        for idx, c in enumerate(citations, 1):
            title = c.get("title", "Unknown") if isinstance(
                c, dict) else "Unknown"
            url = c.get("url", "") if isinstance(c, dict) else ""
            if url:
                st.markdown(f"{idx}. {title}. URL: {url}")
            else:
                st.write(f"{idx}. {title}")

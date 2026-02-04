"""
Results display component for answer and paper references.
"""
import streamlit as st

from utils.api_client import QueryResponse


def render_results_section(response: QueryResponse | None = None) -> None:
    """Render the results section with answer and paper titles."""
    st.header("Results")

    if not st.session_state.get("query_submitted", False):
        st.info("Submit a query above to see results here.")
        return

    if response is None or not isinstance(response, dict):
        st.warning("No response available. Please submit a query.")
        return

    st.subheader("Answer")
    st.write(response["answer"])

    st.divider()
    st.subheader("Relevant Papers")
    papers = response.get("papers", [])
    if not isinstance(papers, list):
        papers = []
    if not papers:
        st.info("No relevant papers found.")
    else:
        for idx, title in enumerate(papers, 1):
            st.write(f"{idx}. {title}")

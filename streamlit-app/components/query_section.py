"""
Query input component with language information.
"""
import streamlit as st


def render_query_section() -> None:
    """
    Render the query input section with language information.
    """
    st.header("Ask a Question")

    # Query input area
    query = st.text_area(
        "Enter your query",
        placeholder="Type your question here...",
        height=100,
        help="You can ask questions in English, Spanish, French, or Italian."
    )

    # Initialize query in session state if not exists
    if "current_query" not in st.session_state:
        st.session_state.current_query = ""

    # Submit button (disabled when query is empty)
    submit_button = st.button(
        "Submit Query", type="primary"
    )

    # Handle query submission
    if submit_button and query.strip():
        st.session_state.current_query = query.strip()
        st.session_state.query_submitted = True
        st.rerun()

    # Store query in session state for display
    if query:
        st.session_state.current_query = query

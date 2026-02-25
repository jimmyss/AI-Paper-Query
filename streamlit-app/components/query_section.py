"""
Query input component for asking questions.
"""
import streamlit as st


def render_query_section() -> None:
    """
    Render the query input section.
    """
    st.header("Ask a Question")

    # Initialize session state if not exists
    if "current_query" not in st.session_state:
        st.session_state.current_query = ""

    # Query input area
    query = st.text_area(
        "Enter your query",
        placeholder="Type your question here...",
        height=100,
        help="You can ask questions in English, Spanish, French, or Italian."
    )

    # Submit button
    submit_button = st.button(
        "Submit Query", type="primary"
    )

    # Handle query submission
    if submit_button and query.strip():
        st.session_state.current_query = query.strip()
        st.session_state.query_submitted = True
        st.session_state.query_result = None
        st.rerun()

    # Store query in session state for display
    if query:
        st.session_state.current_query = query

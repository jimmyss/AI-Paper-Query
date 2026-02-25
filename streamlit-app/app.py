"""
Main Streamlit application for Research Assistant Agent.
"""
import streamlit as st

from components.upload_section import render_upload_section
from components.query_section import render_query_section
from components.results_section import render_results_section
from utils.api_client import submit_query, INDEX_ALGO_OPTIONS


# Page configuration
st.set_page_config(
    page_title="Research Assistant Agent",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Title and description
st.title("Research Assistant Agent")
st.divider()

# Index algorithm selector (used for upload and query)
if "index_algo" not in st.session_state:
    st.session_state.index_algo = "HNSW"
st.selectbox(
    "Index algorithm",
    options=INDEX_ALGO_OPTIONS,
    key="index_algo",
)
st.markdown("<br>", unsafe_allow_html=True)

# Initialize session state variables
if "uploaded_papers" not in st.session_state:
    st.session_state.uploaded_papers = []

if "current_query" not in st.session_state:
    st.session_state.current_query = ""

if "query_submitted" not in st.session_state:
    st.session_state.query_submitted = False

if "query_result" not in st.session_state:
    st.session_state.query_result = None

# Main layout - single column
# Upload section
render_upload_section()

st.markdown("<br>", unsafe_allow_html=True)

# Query section
render_query_section()

st.markdown("<br>", unsafe_allow_html=True)

# Results section
if st.session_state.get("query_submitted") and st.session_state.get("current_query"):
    response = submit_query(
        st.session_state.current_query,
        index_algo=st.session_state.get("index_algo", "HNSW"),
    )
    render_results_section(response)

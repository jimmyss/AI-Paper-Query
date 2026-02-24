"""
Paper upload component with domain selection.
"""
import streamlit as st
from datetime import datetime

from utils.api_client import upload_papers

DOMAIN_OPTIONS = ["AI", "Security", "Other"]


def render_upload_section() -> None:
    """
    Render the paper upload section with multi-file uploader and per-file domain selection.
    Stores uploaded papers in session state.
    """
    st.header("Upload Papers")

    if "uploaded_papers" not in st.session_state:
        st.session_state.uploaded_papers = []

    uploaded_files = st.file_uploader(
        "Choose one or more papers",
        type=["pdf"],
        accept_multiple_files=True,
        key="paper_upload",
    )

    if uploaded_files:
        st.subheader("Set domain for each file")
        header_col1, header_col2 = st.columns([2, 1])
        with header_col1:
            st.caption("**File**")
        with header_col2:
            st.caption("**Domain**")
        file_domains: list[tuple[str, bytes, str]] = []
        for idx, f in enumerate(uploaded_files):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.text(f.name)
            with col2:
                domain = st.selectbox(
                    "Domain",
                    options=DOMAIN_OPTIONS,
                    index=0,
                    key=f"domain_{f.name}_{idx}",
                    label_visibility="collapsed",
                )
            file_domains.append((f.name, f.read(), domain))

        if st.button("Upload all", type="primary"):
            items = [(fb, fn, dom) for fn, fb, dom in file_domains]
            if upload_papers(items):
                for filename, file_bytes, domain in file_domains:
                    paper_metadata = {
                        "filename": filename,
                        "domain": domain,
                        "upload_time": datetime.now(),
                        "file_bytes": file_bytes,
                    }
                    st.session_state.uploaded_papers.append(paper_metadata)
                st.success(f"Successfully uploaded {len(file_domains)} paper(s).")
                st.rerun()
            else:
                st.error("Upload failed. Check that the agent is running.")

    if st.session_state.uploaded_papers:
        st.divider()
        st.subheader("Uploaded Papers")
        with st.expander(f"View {len(st.session_state.uploaded_papers)} uploaded paper(s)", expanded=True):
            for idx, paper in enumerate(st.session_state.uploaded_papers, 1):
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**{idx}. {paper['filename']}**")
                with col2:
                    st.badge(paper["domain"],
                             help=f"Domain: {paper['domain']}")
                with col3:
                    st.caption(paper["upload_time"].strftime("%H:%M:%S"))
                if idx < len(st.session_state.uploaded_papers):
                    st.markdown("<br>", unsafe_allow_html=True)

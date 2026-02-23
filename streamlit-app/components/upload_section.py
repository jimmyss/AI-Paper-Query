"""
Paper upload component with domain selection.
"""
import streamlit as st
from datetime import datetime

from utils.api_client import upload_paper


def render_upload_section() -> None:
    """
    Render the paper upload section with file uploader and domain selection.
    Stores uploaded papers in session state.
    """
    st.header("Upload Papers")

    if "uploaded_papers" not in st.session_state:
        st.session_state.uploaded_papers = []

    uploaded_file = st.file_uploader(
        "Choose the paper",
        type=["pdf"],
        key=f"paper_upload_{len(st.session_state.uploaded_papers)}",
    )

    if uploaded_file is not None:
        domain = st.selectbox(
            "Choose the research domain",
            options=["AI", "Security", "Other"],
            index=0,
        )

        if st.button("Upload", type="primary"):
            file_bytes = uploaded_file.read()
            if upload_paper(file_bytes=file_bytes, filename=uploaded_file.name, domain=domain):
                paper_metadata = {
                    "filename": uploaded_file.name,
                    "domain": domain,
                    "upload_time": datetime.now(),
                    "file_bytes": file_bytes,
                }
                st.session_state.uploaded_papers.append(paper_metadata)
                st.success(
                    f"Successfully uploaded '{uploaded_file.name}' in the {domain} domain!")
                st.rerun()
            else:
                st.error("Upload failed. Check that the agent is running and try again.")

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

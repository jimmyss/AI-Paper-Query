"""
Paper upload component with domain and URL selection per file.
"""
import streamlit as st
from datetime import datetime

from utils.api_client import upload_papers

DOMAIN_OPTIONS = ["AI", "Security", "Other"]


def render_upload_section() -> None:
    """
    Render the paper upload section with multi-file uploader and per-file domain and URL.
    Both domain and URL are required for each file. Stores uploaded papers in session state.
    """
    st.header("Upload Papers")

    if "uploaded_papers" not in st.session_state:
        st.session_state.uploaded_papers = []
    if "last_index_time_s" not in st.session_state:
        st.session_state.last_index_time_s = None

    uploaded_files = st.file_uploader(
        "Choose one or more papers",
        type=["pdf"],
        accept_multiple_files=True,
        key="paper_upload",
    )

    if uploaded_files:
        st.subheader("Set domain and URL for each file")
        header_col1, header_col2, header_col3 = st.columns([2, 1, 2])
        with header_col1:
            st.caption("**File**")
        with header_col2:
            st.caption("**Domain**")
        with header_col3:
            st.caption("**URL**")
        file_domains: list[tuple[str, bytes, str, str]] = []
        for idx, f in enumerate(uploaded_files):
            col1, col2, col3 = st.columns([2, 1, 2])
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
            with col3:
                url = st.text_input(
                    "URL",
                    value="",
                    key=f"url_{f.name}_{idx}",
                    placeholder="https://...",
                    label_visibility="collapsed",
                )
            file_domains.append((f.name, f.read(), domain, (url or "").strip()))

        all_urls_filled = all(url for _, _, _, url in file_domains)
        if not all_urls_filled:
            st.warning("Please enter a URL for every file.")
        if st.button("Upload all", type="primary", disabled=not all_urls_filled):
            items = [(fb, fn, dom, url) for fn, fb, dom, url in file_domains]
            index_algo = st.session_state.get("index_algo", "HNSW")
            result = upload_papers(items, index_algo=index_algo)
            if result.get("ok"):
                for filename, file_bytes, domain, url in file_domains:
                    paper_metadata = {
                        "filename": filename,
                        "domain": domain,
                        "url": url,
                        "upload_time": datetime.now(),
                        "file_bytes": file_bytes,
                    }
                    st.session_state.uploaded_papers.append(paper_metadata)
                st.session_state.last_index_time_s = result.get("index_time_s")
                st.success(f"Successfully uploaded {len(file_domains)} paper(s).")
                st.rerun()
            else:
                st.error("Upload failed. Check that the agent is running.")

    if st.session_state.uploaded_papers:
        st.divider()
        st.subheader("Uploaded Papers")
        with st.expander(f"View {len(st.session_state.uploaded_papers)} uploaded paper(s)", expanded=True):
            for idx, paper in enumerate(st.session_state.uploaded_papers, 1):
                col1, col2, col3, col4 = st.columns([3, 1, 2, 1])
                with col1:
                    st.write(f"**{idx}. {paper['filename']}**")
                with col2:
                    st.badge(paper["domain"],
                             help=f"Domain: {paper['domain']}")
                with col3:
                    url = paper.get("url", "")
                    if url:
                        st.markdown(f"[{url[:50]}{'...' if len(url) > 50 else ''}]({url})")
                    else:
                        st.caption("—")
                with col4:
                    st.caption(paper["upload_time"].strftime("%H:%M:%S"))
                if idx < len(st.session_state.uploaded_papers):
                    st.markdown("<br>", unsafe_allow_html=True)
        if st.session_state.last_index_time_s is not None:
            st.caption(f"Last indexing time: **{st.session_state.last_index_time_s:.3f}** s")

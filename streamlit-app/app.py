import requests
import streamlit as st

AGENT_URL = "http://localhost:8000"

st.title("Research Assistant")

if st.button("Check Agent Health"):
    try:
        resp = requests.get(f"{AGENT_URL}/health", timeout=5)
        resp.raise_for_status()
        st.success(f"Agent is healthy: {resp.json()}")
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to agent. Is it running on localhost:8000?")
    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")

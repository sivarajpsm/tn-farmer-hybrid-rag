"""
STEP 8: The only place in the frontend that talks to the API.
"""

import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 90


def call_api(method, path, data=None):
    """
    Send a request to the API and return the answer.

    method: "GET" to read something, "POST" to send data
    Returns None if something went wrong, after showing the reason.
    """
    try:
        response = requests.request(
            method, BACKEND_URL + path, json=data, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError:
        st.error("The API is not running. Start it first (see Step 7).")
    except requests.RequestException as error:
        st.error(f"The API could not answer: {error}")
    return None

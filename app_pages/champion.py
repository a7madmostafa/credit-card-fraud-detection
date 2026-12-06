"""
champion.py - get the @champion model for the app pages (not a page, it has no st.Page).

Home and Predict both use it -> one place, one cache.
"""

import streamlit as st

from predict import get_champion_version, load_model_version


# @st.cache_resource -> load each version only ONCE (the key is the version number)
@st.cache_resource
def load_cached(version):
    return load_model_version(version)


def get_model():
    """The current @champion model, or None if there is no model yet.

    On every page run: read which version is @champion (models/champion/info.json, fast),
    then load it from the cache.
    main.py exported a new champion? -> a new key -> the new model is loaded.
    """
    version = get_champion_version()
    if version is None:
        return None
    return load_cached(version)

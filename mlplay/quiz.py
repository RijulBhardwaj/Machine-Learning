"""Checkpoint questions with instant feedback (Streamlit widget helper)."""
from __future__ import annotations

import streamlit as st


def checkpoint(key: str, questions: list[tuple[str, list[str], int, str]]) -> None:
    """Render questions as (prompt, options, correct_index, explanation) with instant feedback."""
    st.subheader("Check your understanding")
    for i, (prompt, options, correct, why) in enumerate(questions):
        ans = st.radio(prompt, options, index=None, key=f"{key}_q{i}")
        if ans is not None:
            if options.index(ans) == correct:
                st.success(f"Correct. {why}")
            else:
                st.error(f"Not quite. {why}")

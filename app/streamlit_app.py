"""Streamlit UI for loan default prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from predict import predict  # noqa: E402


def _inputs_to_dataframe(
    annual_income: float,
    loan_amount: float,
    interest_rate: float,
    credit_score: float,
) -> pd.DataFrame:
    """
    Map UI fields to column names aligned with typical loan / training features.

    FICO range columns are set from a single score so downstream ``fico_avg`` matches
    the entered credit score. ``term`` defaults to 36 months for derived ratios.
    """
    return pd.DataFrame(
        [
            {
                "annual_inc": annual_income,
                "loan_amnt": loan_amount,
                "int_rate": interest_rate,
                "fico_range_low": credit_score,
                "fico_range_high": credit_score,
                "term": 36,
            }
        ]
    )


def main() -> None:
    st.set_page_config(
        page_title="Loan Default Prediction",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 640px; }
        div[data-testid="stVerticalBlock"] > div:has(div[data-baseweb="input"]) label {
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Loan Default Prediction System")
    st.caption(
        "Enter borrower and loan details below. Results use your trained model in "
        "`models/` and are indicative only—not financial advice."
    )

    col1, col2 = st.columns(2)
    with col1:
        annual_income = st.number_input(
            "Annual income ($)",
            min_value=0.0,
            value=75_000.0,
            step=1_000.0,
            format="%.0f",
            help="Total annual income before taxes.",
        )
        interest_rate = st.number_input(
            "Interest rate (%)",
            min_value=0.0,
            max_value=40.0,
            value=12.0,
            step=0.1,
            format="%.2f",
            help="Annual interest rate on the loan.",
        )
    with col2:
        loan_amount = st.number_input(
            "Loan amount ($)",
            min_value=0.0,
            value=15_000.0,
            step=500.0,
            format="%.0f",
            help="Requested loan principal.",
        )
        credit_score = st.number_input(
            "Credit score",
            min_value=300.0,
            max_value=850.0,
            value=700.0,
            step=1.0,
            format="%.0f",
            help="Representative FICO-style score (300–850).",
        )

    st.divider()
    submitted = st.button("Predict default risk", type="primary", use_container_width=True)

    if submitted:
        try:
            df = _inputs_to_dataframe(
                annual_income=annual_income,
                loan_amount=loan_amount,
                interest_rate=interest_rate,
                credit_score=credit_score,
            )
            result = predict(df)
            pred = int(np.asarray(result, dtype=int).ravel()[0])

            st.subheader("Result")
            if pred == 1:
                st.warning("**High Risk** — the model flags this profile as more likely to default.")
            else:
                st.success("**Low Risk** — the model flags this profile as less likely to default.")
        except FileNotFoundError as e:
            st.error(
                "Model or scaler not found. Train the pipeline first and ensure "
                "`models/model.pkl` and `models/scaler.pkl` exist.\n\n"
                f"Details: `{e}`"
            )
        except Exception as e:
            st.error(f"Prediction failed: `{e}`")


if __name__ == "__main__":
    main()

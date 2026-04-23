"""Streamlit web app for loan default prediction."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from predict import predict  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Loan Default Prediction System", layout="centered")

    st.title("Loan Default Prediction System")
    st.caption("Enter loan details and get an instant risk prediction.")

    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=75000.0,
            step=1000.0,
            format="%.0f",
        )
        interest_rate = st.number_input(
            "Interest Rate",
            min_value=0.0,
            max_value=60.0,
            value=12.0,
            step=0.1,
            format="%.2f",
        )
    with col2:
        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=15000.0,
            step=500.0,
            format="%.0f",
        )
        credit_score = st.number_input(
            "Credit Score",
            min_value=300.0,
            max_value=850.0,
            value=700.0,
            step=1.0,
            format="%.0f",
        )

    st.divider()
    if st.button("Predict", type="primary", use_container_width=True):
        try:
            # Use raw-dataset-friendly keys; preprocessing normalizes them.
            payload = {
                "Income": income,
                "LoanAmount": loan_amount,
                "InterestRate": interest_rate,
                "CreditScore": credit_score,
                "LoanTerm": 36,
            }
            pred = predict(payload)
            if pred == 1:
                st.error("High Risk")
            else:
                st.success("Low Risk")
        except FileNotFoundError as e:
            st.warning(
                "Model artifacts not found. Run training first to generate:\n"
                "- `models/model.pkl`\n"
                "- `models/scaler.pkl`\n"
                "- `models/feature_columns.json`\n\n"
                f"Details: `{e}`"
            )
        except (EOFError, ValueError) as e:
            st.warning(
                "Model artifacts look empty or corrupted (common when placeholders exist). "
                "Please run training again.\n\n"
                f"Details: `{type(e).__name__}: {e}`"
            )
        except Exception as e:
            st.error(f"Prediction failed: `{type(e).__name__}: {e}`")
            with st.expander("Show debug details"):
                st.code(traceback.format_exc())


if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# Configure the Streamlit page
st.set_page_config(
    page_title="Loan Approval and Lender Optimization",
    layout="wide"
)

# Load the trained decision tree model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "my_model.pkl"
    with open(model_path, "rb") as file:
        return pickle.load(file)

model = load_model()

# Application title and description
st.title("Loan Approval and Lender Optimization")

st.write(
    "This application uses a trained decision tree model "
    "to estimate loan approval probabilities and identify "
    "the lender with the highest expected referral revenue."
)



# Applicant input fields
st.header("Applicant Information")

st.caption(
    "Educational simulation only. Use hypothetical "
    "applicant information."
)

col1, col2 = st.columns(2)

with col1:
    requested_amount = st.number_input(
        "Requested Loan Amount ($)",
        min_value=0,
        value=10000,
        step=500
    )

    fico_score = st.number_input(
        "FICO Score",
        min_value=300,
        max_value=850,
        value=650
    )

    monthly_income = st.number_input(
        "Monthly Gross Income ($)",
        min_value=0,
        value=5000,
        step=100
    )

    monthly_housing = st.number_input(
        "Monthly Housing Payment ($)",
        min_value=0,
        value=1500,
        step=100
    )

with col2:
    reason = st.selectbox(
        "Loan Purpose",
        [
            "Cover an Unexpected Cost",
            "Credit Card Refinancing",
            "Debt Consolidation",
            "Home Improvement",
            "Major Purchase",
            "Other"
        ]
    )

    employment_status = st.selectbox(
        "Employment Status",
        ["Full Time", "Part Time", "Unemployed"]
    )

    employment_sector = st.selectbox(
        "Employment Sector",
        [
            "Unknown",
            "Communication Services",
            "Consumer Discretionary",
            "Consumer Staples",
            "Energy",
            "Financials",
            "Health Care",
            "Industrials",
            "Information Technology",
            "Materials",
            "Real Estate",
            "Utilities"
        ]
    )

    bankruptcy = st.selectbox(
        "Previous Bankruptcy or Foreclosure",
        ["No", "Yes"]
    )



# Convert applicant information into model-ready features
def prepare_input(lender):

    # Initialize all 25 model features to zero
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model.feature_names_in_
    )

    # Assign numerical features
    input_data["Requested_Loan_Amount"] = requested_amount
    input_data["FICO_score"] = fico_score
    input_data["Monthly_Gross_Income"] = monthly_income
    input_data["Monthly_Housing_Payment"] = monthly_housing
    input_data["Ever_Bankrupt_or_Foreclose"] = int(bankruptcy == "Yes")

    # Encode loan purpose
    reason_mapping = {
        "Credit Card Refinancing": "Reason_credit_card_refinancing",
        "Debt Consolidation": "Reason_debt_conslidation",
        "Home Improvement": "Reason_home_improvement",
        "Major Purchase": "Reason_major_purchase",
        "Other": "Reason_other"
    }

    if reason in reason_mapping:
        input_data[reason_mapping[reason]] = 1

    # Encode employment status
    if employment_status == "Part Time":
        input_data["Employment_Status_part_time"] = 1
    elif employment_status == "Unemployed":
        input_data["Employment_Status_unemployed"] = 1

    # Encode employment sector
    if employment_sector != "Unknown":
        sector_column = (
            "Employment_Sector_"
            + employment_sector.lower().replace(" ", "_")
        )
        input_data[sector_column] = 1

    # Encode lender
    if lender == "B":
        input_data["Lender_B"] = 1
    elif lender == "C":
        input_data["Lender_C"] = 1

    return input_data



# Referral payouts for each lender
payouts = {
    "A": 250,
    "B": 350,
    "C": 150
}

# Generate predictions when the button is clicked
if st.button("Evaluate Applicant", type="primary"):

    results = []

    for lender, payout in payouts.items():

        # Prepare applicant features for each lender
        input_data = prepare_input(lender)

        # Calculate approval probability
        probability = model.predict_proba(input_data)[0][1]

        # Calculate expected referral revenue
        expected_revenue = probability * payout

        # Store results
        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Referral Payout": payout,
            "Expected Revenue": expected_revenue
        })

    results_df = pd.DataFrame(results)

    # Identify the lender with the highest expected revenue
    best_lender = results_df.loc[
        results_df["Expected Revenue"].idxmax()
    ]

    # Display results
    st.header("Lender Evaluation Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Recommended Lender",
            f"Lender {best_lender['Lender']}"
        )

    with col2:
        st.metric(
            "Approval Probability",
            f"{best_lender['Approval Probability']:.2%}"
        )

    with col3:
        st.metric(
            "Expected Revenue",
            f"${best_lender['Expected Revenue']:.2f}"
        )

    # Display lender comparison
    st.subheader("Lender Comparison")

    st.dataframe(
        results_df.style.format({
            "Approval Probability": "{:.2%}",
            "Referral Payout": "${:,.2f}",
            "Expected Revenue": "${:,.2f}"
        }),
        hide_index=True
    )

    # Visualize expected revenue by lender
    st.subheader("Expected Revenue by Lender")

    st.bar_chart(
        results_df.set_index("Lender")["Expected Revenue"]
    )

    st.caption(
        "Results are model-based estimates for educational "
        "purposes, not actual lending decisions or guaranteed revenue."
    )


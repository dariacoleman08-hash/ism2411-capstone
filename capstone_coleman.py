"""
ISM2411 Capstone - Accounts Payable Ledger Analysis
Author: Your Name
Date: December 6, 2026

Business Questions:
    1.
    2.
    3.

AI Disclosure: ChatGPT generated and explained inspection
and cleaning code, suggested cleaning decisions, and
assisted with organizing the script.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── 1. LOAD ──────────────────────────────

DATA_FILE = "data/capstone_accounting.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality observations:
# Column names contain spaces and capital letters.
# Invoice dates contain missing and invalid values.
# Invoice amounts are stored as text.
# Expense categories contain spelling errors.
# Departments and payment days have missing values.
# The dataset contains duplicate invoices.
# Some payment times are recorded as 9999.

# ── 2. CLEAN ─────────────────────────────

# Standardize column names.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert dates without inventing missing dates.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], format="mixed", errors="coerce"
)

# Convert invoice amounts to numeric values.
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)

# Keep negative amounts because they represent credit memos.
# Standardize categories to prevent separate groupings.
df["expense_category"] = df["expense_category"].str.strip().str.title()

df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})
# Remove duplicate invoices to avoid double-counting.
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

# Preserve invoice amounts without guessing departments.
df["department"] = df["department"].fillna("Unknown")

# Replace impossible payment times without losing invoices.
df["days_to_pay"] = df["days_to_pay"].replace(9999, float("nan"))

# Keep missing dates and payment times instead of guessing.
# Exclude them from calculations that require those values.
print("Clean shape:", df.shape)
print("Missing values:", df.isnull().sum())

# ── 3. DERIVED COLUMNS ───────────────────

# Extract month and quarter to analyze spending over time.
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

print("\nDerived Columns:")
print(df[["invoice_date", "month", "quarter"]].head())

# Convert payment terms into allowed payment days.
df["allowed_days"] = df["payment_terms"].map({
    "Net 15": 15,
    "Net 30": 30,
    "Net 60": 60
})

# Identify late payments.
df["late_payment"] = (
    df["days_to_pay"] > df["allowed_days"]
).astype("boolean")

# Unknown payment times cannot be classified.
df.loc[df["days_to_pay"].isna() |
       df["allowed_days"].isna(), "late_payment"] = pd.NA

print("\nLate Payment Counts:")
print(df["late_payment"].value_counts(dropna=False))

# ── 4. DESCRIPTIVE SUMMARY ───────────────

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nNet Spending by Department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ──────────────
# Which vendors and payment terms get paid late most often?
late_rates = df.groupby(
    ["vendor", "payment_terms"]
)["late_payment"].mean() * 100

print("\nLate Payment Rates (%):")
print(late_rates.round(2))

late_rates.unstack().plot(kind="barh", figsize=(10, 8))

plt.title("Late Payment Rates by Vendor and Payment Terms")
plt.xlabel("Late Payments (%)")
plt.ylabel("Vendor")
plt.legend(title="Payment Terms")
plt.tight_layout()
plt.savefig("charts/q1_late_payments.png", dpi=150, bbox_inches="tight")
# plt.show()
plt.close()
print("\nHighest Late Payment Rates:")
print(late_rates.sort_values(ascending=False).head())
#Finding 1- Late payments
# - Suncoast Travel Group: 65.85% late-payment rate.
# - Net 15: 50.69% late-payment rate overall.
# Net 60: 25.83% late-payment rate overall.
# Late payments matter to the company because they need money in order to pay employees,
# buy supplies, and keep the business running overall. 

# ── 6. BUSINESS QUESTION 2 ──────────────
# Which departments spend most, and on what?
department_spending = df.groupby(
    ["department", "expense_category"]
)["amount"].sum().unstack(fill_value=0)

print("\nSpending by Department and Category:")
print(department_spending.round(2))

department_spending.plot(
    kind="bar", stacked=True, figsize=(11, 6),
    colormap="tab20"
)

plt.title("Net Spending by Department and Expense Category")
plt.xlabel("Department")
plt.ylabel("Net Spending ($)")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Expense Category", bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.savefig("charts/q2_department_spending.png", dpi=150, bbox_inches="tight")
# plt.show()
plt.close()
# Finding 2- Department spending
# - Information Technology spending: $4,927,392.79
# - Software spending within IT: $3,214,839.52
# - Software represents approximately 65.24% of IT spending.
# Management should really pay attention to software spending because companies
# can waste money on software they rarely use, no longer need, or even something they have similar too.


# ── 7. BUSINESS QUESTION 3 ──────────────
# Does spending increase at the beginning or end of the year?
monthly_spending = df.groupby("month")["amount"].sum()

print("\nMonthly Net Spending:")
print(monthly_spending.round(2))

plt.figure(figsize=(10, 6))
plt.plot(monthly_spending.index, monthly_spending.values,
         marker="o", color="teal")

plt.title("Monthly Net Spending in 2025")
plt.xlabel("Month")
plt.ylabel("Net Spending ($)")
plt.xticks(range(1, 13))
plt.ticklabel_format(style="plain", axis="y")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("charts/q3_monthly_spending.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nJanuary Spending:", monthly_spending.loc[1])
print("December Spending:", monthly_spending.loc[12])
print("Average Monthly Spending:", monthly_spending.mean())

print("\nQuarterly Spending:")
print(df.groupby("quarter")["amount"].sum())
# Finding 3 - Monthly spending
# January: $2,827,956.19
# December: $2,413,923.74
# Monthly average: $1,653, 819.75
# The company could prepare its budget for higher spending months like January and December
# by reviewing past expenses and definitely reviewing over everything when spending increases.

# ── 8. SAVE CLEAN DATA ──────────────────

df.to_csv("data/clean_data.csv", index=False)

print("\nClean data saved to data/clean_data.csv")
print("\nIT Spending by Category:")
print(department_spending.loc["Information Technology"].sort_values(ascending=False))

print("\nLate Payment Rates by Terms:")
print(df.groupby("payment_terms")["late_payment"].mean() * 100)
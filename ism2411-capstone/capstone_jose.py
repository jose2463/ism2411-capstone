
"""
ISM2411 Capstone — Accounting Dataset Analysis
Author: [Jose Fernandez]
Date:   [Submission Date]

Business Questions:
  1. Which expense categories cost the business the most?
  2. How does company spending change from month to month?
  3. Which vendors take the longest to get paid?

AI Disclosure: Used AI for understanding pandas.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_accounting.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert invoice_date to datetime
# Invalid dates become NaT so they can be identified and removed.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

# Drop rows missing essential invoice information
# Reason: invoices need an invoice number and date to be tracked.
df = df.dropna(subset=["invoice_number", "invoice_date"])

# Convert amount to a numeric data type
# Remove dollar signs and commas if they are present.
df["amount"] = (
    df["amount"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

# Remove rows missing an amount
# Reason: an invoice without an amount cannot be included in spending totals.
df = df.dropna(subset=["amount"])

# Convert days_to_pay to numeric
df["days_to_pay"] = pd.to_numeric(
    df["days_to_pay"], errors="coerce"
)

# Fill missing descriptive information with Unknown
# Reason: keeping these invoices allows them to remain in spending totals.
df["vendor"] = df["vendor"].fillna("Unknown")
df["expense_category"] = df["expense_category"].fillna("Unknown")
df["department"] = df["department"].fillna("Unknown")
df["payment_terms"] = df["payment_terms"].fillna("Unknown")

# Remove exact duplicate rows
# Reason: duplicate records could cause expenses to be counted twice.
df = df.drop_duplicates()

print("Clean shape:", df.shape)
print(df.isnull().sum())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Extract month and year from invoice_date
df["month"] = df["invoice_date"].dt.month
df["year"] = df["invoice_date"].dt.year

# Extract quarter from invoice_date
df["quarter"] = df["invoice_date"].dt.quarter


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────

print("\nDescriptive statistics:")
print(df.describe())

print("\nExpenses by category:")
print(
    df.groupby("expense_category")["amount"]
    .sum()
    .reset_index()
    .sort_values("amount", ascending=False)
)

print("\nExpenses by department:")
print(
    df.groupby("department")["amount"]
    .sum()
    .reset_index()
    .sort_values("amount", ascending=False)
)


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which expense categories cost the business the most?

by_category = (
    df.groupby("expense_category")["amount"]
    .sum()
    .reset_index()
    .sort_values("amount", ascending=False)
)

print("\nExpenses by category:")
print(by_category)

# Identify the category with the highest expenses
top_category = by_category.iloc[0]

print(
    f"Highest expense category: {top_category['expense_category']} "
    f"(${top_category['amount']:,.2f})"
)

# Bar chart is appropriate for comparing separate categories.
plt.figure(figsize=(11, 6))

plt.bar(
    by_category["expense_category"],
    by_category["amount"],
    color="#CFC493"
)

plt.title("Total Expenses by Category")
plt.xlabel("Expense Category")
plt.ylabel("Total Expenses ($)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/q1_expenses_by_category.png")
plt.show()

# Finding: The category with the highest expenses is printed above.


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: How does company spending change from month to month?

monthly = (
    df.groupby("month")["amount"]
    .sum()
    .reset_index()
    .sort_values("month")
)

print("\nMonthly expenses:")
print(monthly)

# Find the month with the highest expenses
peak_month = monthly.loc[monthly["amount"].idxmax()]

print(
    f"Highest spending month: {int(peak_month['month'])} "
    f"with ${peak_month['amount']:,.2f}"
)

# Line chart is appropriate for showing changes over time.
plt.figure(figsize=(10, 6))

plt.plot(
    monthly["month"],
    monthly["amount"],
    marker="o",
    color="#8FAF9D"
)

plt.xticks(range(1, 13))
plt.title("Monthly Company Expenses")
plt.xlabel("Month")
plt.ylabel("Total Expenses ($)")
plt.tight_layout()

plt.savefig("charts/q2_monthly_expenses.png")
plt.show()

# Finding: The peak spending month is printed above.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Which vendors take the longest to get paid?

by_vendor = (
    df.groupby("vendor")
    .agg({
        "days_to_pay": "mean",
        "invoice_number": "count"
    })
    .reset_index()
)

by_vendor = by_vendor.dropna(subset=["days_to_pay"])

by_vendor = by_vendor.sort_values(
    "days_to_pay", ascending=False
)

print("\nAverage payment time by vendor:")
print(by_vendor)

# Identify the vendor with the longest average payment time
slowest_vendor = by_vendor.iloc[0]

print(
    f"Longest average payment time: {slowest_vendor['vendor']} "
    f"({slowest_vendor['days_to_pay']:.2f} days)"
)

# Bar chart compares average payment times between vendors.
plt.figure(figsize=(10, 6))

sns.barplot(
    data=by_vendor.head(10),
    x="vendor",
    y="days_to_pay",
    color="#CFC493"
)

plt.title("Top 10 Vendors by Average Days to Pay")
plt.xlabel("Vendor")
plt.ylabel("Average Days to Pay")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/q3_vendor_payment_times.png")
plt.show()

# Finding: The vendor with the longest average payment time is printed above.


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/clean_accounting.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_accounting.csv")

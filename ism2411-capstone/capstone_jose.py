"""
ISM2411 Capstone — Accounting Dataset Analysis
Author: [Jose Fernandez]
Date:   [12-07-2026]

Business Questions:
  1. Which expense categories account for the largest percentage
     of total company spending? Who were the main vendors involved?
  2. Which month has the highest company spending, and how does
     it compare to the average monthly spending?
  3. Which vendors have the longest average payment times, and
     how do they compare to the company's overall average payment time?

AI Disclosure: Used AI to understand pandas, fix plotting issues,
understand accounting data, and revise code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_accounting.csv"

# Parse the invoice dates when loading the CSV
df = pd.read_csv(DATA_FILE, parse_dates=["Invoice Date"])

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Invalid dates become NaT
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

# Drop rows missing essential invoice information
df = df.dropna(subset=["invoice_number", "invoice_date"])

# Remove dollar signs and commas from amount
df["amount"] = (
    df["amount"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

# Convert amount to a numeric data type
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

# Remove rows missing an amount
df = df.dropna(subset=["amount"])

# Convert days_to_pay to numeric
df["days_to_pay"] = pd.to_numeric(
    df["days_to_pay"], errors="coerce"
)

# Fill missing descriptive information
df["vendor"] = df["vendor"].fillna("Unknown")
df["expense_category"] = df["expense_category"].fillna("Unknown")
df["department"] = df["department"].fillna("Unknown")
df["payment_terms"] = df["payment_terms"].fillna("Unknown")

# Standardize category and department values
df["expense_category"] = df["expense_category"].str.strip().str.title()
df["department"] = df["department"].str.strip().str.title()
# Correct spelling errors in expense categories
df["expense_category"] = df["expense_category"].replace({
    "Sofware": "Software",
    "Office Suplies": "Office Supplies"
})

# Remove extra spaces from vendor names
df["vendor"] = df["vendor"].str.strip()

# Remove exact duplicate rows
df = df.drop_duplicates()

# Replace 9999 with a missing value if confirmed as a placeholder
# Keep the invoice because its expense amount may still be valid
df["days_to_pay"] = df["days_to_pay"].replace(9999, float("nan"))

print("Clean shape:", df.shape)
print(df.isnull().sum())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Extract month for monthly spending analysis
df["month"] = df["invoice_date"].dt.month


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────

print("\nDescriptive statistics:")

# Only summarize actual measurements
print(df[["amount", "days_to_pay"]].describe())

print("\nExpenses by department:")
print(
    df.groupby("department")["amount"]
    .sum()
    .reset_index()
    .sort_values("amount", ascending=False)
)


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which expense categories account for the largest
# percentage of total company spending?
# Who were the main vendors involved?

by_category = (
    df.groupby("expense_category")["amount"]
    .sum()
    .reset_index()
    .sort_values("amount", ascending=False)
)

# Calculate total company spending
total_spending = by_category["amount"].sum()

if not by_category.empty and total_spending > 0:

    # Calculate each category's percentage of total spending
    by_category["percentage"] = (
        by_category["amount"] / total_spending * 100
    ).round(2)

    print("\nExpenses by category:")
    print(by_category)

    # Identify the category with the highest expenses
    top_category = by_category.iloc[0]

    print(f"Total company spending: ${total_spending:,.2f}")

    print(
        f"Highest expense category: "
        f"{top_category['expense_category']}"
    )

    print(
        f"Total expenses: ${top_category['amount']:,.2f}"
    )

    print(
        f"Percentage of total spending: "
        f"{top_category['percentage']:.2f}%"
    )

    # Bar chart compares spending percentages across categories
    plt.figure(figsize=(11, 6))

    plt.bar(
        by_category["expense_category"],
        by_category["percentage"],
        color="#CFC493"
    )

    plt.title("Percentage of Total Spending by Category")
    plt.xlabel("Expense Category")
    plt.ylabel("Percentage of Total Spending")

    # Format the y-axis with percentage signs
    plt.gca().yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, pos: f"{x:.0f}%")
    )

    plt.tight_layout()

    plt.savefig("charts/q1_expenses_by_category.png", dpi=150, bbox_inches="tight")
    plt.show()

else:
    print("Unable to calculate spending percentages.")

# Additional analysis: Software spending by vendor
software = df[df["expense_category"] == "Software"]

software_by_vendor = (
    software.groupby("vendor")["amount"]
    .agg(["sum", "count", "mean"])
    .reset_index()
    .sort_values("sum", ascending=False)
)

software_by_vendor.columns = [
    "vendor",
    "total_spending",
    "invoice_count",
    "average_invoice_amount"
]

print("\nSoftware spending by vendor:")
print(software_by_vendor)


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which month has the highest company spending,
# and how does it compare to the average monthly spending?

monthly = (
    df.groupby("month")["amount"]
    .sum()
    .reset_index()
    .sort_values("month")
)

print("\nMonthly expenses:")
print(monthly)

if not monthly.empty:

    # Calculate average monthly spending
    average_spending = monthly["amount"].mean()

    # Identify the month with the highest spending
    peak_month = monthly.loc[monthly["amount"].idxmax()]

    print(
        f"Average monthly spending: ${average_spending:,.2f}"
    )

    print(
        f"Highest spending month: {int(peak_month['month'])}"
    )

    print(
        f"Highest monthly spending: ${peak_month['amount']:,.2f}"
    )

    # Calculate the percentage above average
    if average_spending > 0:

        percentage_above_average = (
            (peak_month["amount"] - average_spending)
            / average_spending
        ) * 100

        print(
            f"Percentage above average: "
            f"{percentage_above_average:.2f}%"
        )

    # Line chart shows spending changes over time
    plt.figure(figsize=(10, 6))

    plt.plot(
        monthly["month"],
        monthly["amount"],
        marker="o",
        color="#8FAF9D",
        label="Monthly Spending"
    )

    # Horizontal line represents average monthly spending
    plt.axhline(
        y=average_spending,
        color="red",
        linestyle="--",
        label="Average Monthly Spending"
    )

    plt.title("Monthly Company Expenses Compared to Average")
    plt.xlabel("Month")
    plt.ylabel("Total Expenses ($)")

    # Format the y-axis with dollar signs and commas
    plt.gca().yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    )

    # Display months 1 through 12 without slanted labels
    plt.xticks(range(1, 13), rotation=0)

    plt.legend()
    plt.tight_layout()

    plt.savefig("charts/q2_monthly_expenses.png", dpi=150, bbox_inches="tight")
    plt.show()


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Which vendors have the longest average payment
# times, and how do they compare to the company's overall
# average payment time?

# Exclude missing payment times
payment_data = df.dropna(subset=["days_to_pay"])

# Calculate overall average payment time
overall_average = payment_data["days_to_pay"].mean()

# Exclude unknown vendors from the vendor comparison
payment_data = payment_data[payment_data["vendor"] != "Unknown"]

# Calculate average payment time and invoice count per vendor
by_vendor = (
    payment_data.groupby("vendor")
    .agg({
        "days_to_pay": ["mean", "count"]
    })
    .reset_index()
)

# Rename columns
by_vendor.columns = [
    "vendor",
    "average_days_to_pay",
    "invoice_count"
]

# Calculate the difference from the overall average
by_vendor["difference_from_average"] = (
    by_vendor["average_days_to_pay"] - overall_average
).round(2)

# Sort vendors from longest to shortest average payment time
by_vendor = by_vendor.sort_values(
    "average_days_to_pay", ascending=False
)

print("\nAverage payment time by vendor:")
print(by_vendor)

if not by_vendor.empty:

    print(
        f"Overall average payment time: "
        f"{overall_average:.2f} days"
    )

    # Identify the vendor with the longest average payment time
    slowest_vendor = by_vendor.iloc[0]

    print(
        f"Vendor with longest payment time: "
        f"{slowest_vendor['vendor']}"
    )

    print(
        f"Average payment time: "
        f"{slowest_vendor['average_days_to_pay']:.2f} days"
    )

    print(
        f"Difference from overall average: "
        f"{slowest_vendor['difference_from_average']:.2f} days"
    )

    print(
        f"Number of invoices: "
        f"{slowest_vendor['invoice_count']:,}"
    )

    # Bar chart compares average payment times between vendors
    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=by_vendor.head(10),
        x="vendor",
        y="average_days_to_pay",
        color="#CFC493"
    )

    # Horizontal line represents overall average payment time
    plt.axhline(
        y=overall_average,
        color="red",
        linestyle="--",
        label="Overall Average Payment Time"
    )

    plt.title("Top 10 Vendors Compared to Average Payment Time")
    plt.xlabel("Vendor")
    plt.ylabel("Average Days to Pay")

    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()

    plt.savefig("charts/q3_vendor_payment_times.png", dpi=150, bbox_inches="tight")
    plt.show()


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")

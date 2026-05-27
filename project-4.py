from pathlib import Path
import re
import os

import matplotlib
try:
    matplotlib.use("TkAgg")  # Enable popup chart windows on desktop environments
except Exception:
    matplotlib.use("Agg")  # Fallback for non-GUI environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ------------------------------------------------------------
# PROJECT-4: Data Analytics Project 4 – Industrial Training Kit
# ------------------------------------------------------------

INPUT_FILE = Path(r"C:\Users\Ayesha Asna\Downloads\Dataset for Data Analytics (3).xlsx")
BASE_OUTPUT_DIR = Path(r"D:\DECODESLAB INTERNSHIP\PROJECT-4")
CHARTS_DIR = BASE_OUTPUT_DIR / "charts"
INSIGHTS_FILE = BASE_OUTPUT_DIR / "project4_insights_and_recommendations.txt"
CLEAN_DATA_FILE = BASE_OUTPUT_DIR / "project4_cleaned_dataset.xlsx"
SHOW_CHART_POPUPS = os.environ.get("PROJECT4_SHOW_POPUPS", "1") == "1" and matplotlib.get_backend().lower() != "agg"


def print_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def clean_text(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def save_chart(fig, filename: str):
    output_path = CHARTS_DIR / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved chart: {output_path}")
    if SHOW_CHART_POPUPS:
        # Non-blocking popup while script continues running.
        plt.show(block=False)
        plt.pause(0.4)
    else:
        plt.close(fig)


def main():
    try:
        BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)

        print_section("PROJECT-4 STARTED: LOAD DATA")
        print(f"Input file: {INPUT_FILE}")
        df = pd.read_excel(INPUT_FILE)
        df.columns = [str(c).strip() for c in df.columns]
        print(f"Loaded dataset with shape: {df.shape[0]} rows x {df.shape[1]} columns")

        # --------------------------
        # Data cleaning/preprocessing
        # --------------------------
        print_section("STEP 1: DATA CLEANING & PREPROCESSING")
        original_rows = len(df)
        original_missing = int(df.isna().sum().sum())
        print(f"Initial missing values: {original_missing}")

        # Normalize text columns
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].apply(clean_text)

        # Convert likely date columns
        date_col = None
        for col in df.columns:
            if "date" in col.lower() or "time" in col.lower():
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > 0:
                    df[col] = parsed
                    date_col = col
                    break

        # Convert likely numeric columns
        numeric_cols = []
        for col in df.columns:
            if col == date_col:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_cols.append(col)
                continue
            candidate = pd.to_numeric(df[col], errors="coerce")
            if candidate.notna().mean() >= 0.85:
                df[col] = candidate
                numeric_cols.append(col)

        # Remove duplicates
        duplicate_rows_removed = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()

        # Fill missing values logically
        for col in df.columns:
            if df[col].isna().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                mode_val = df[col].mode(dropna=True)
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val.iloc[0])
            else:
                mode_val = df[col].mode(dropna=True)
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val.iloc[0])

        final_missing = int(df.isna().sum().sum())
        print(f"Duplicate rows removed: {duplicate_rows_removed}")
        print(f"Missing values after cleaning: {final_missing}")
        print(f"Final dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")

        # Save cleaned dataset
        df.to_excel(CLEAN_DATA_FILE, index=False)
        print(f"Saved cleaned dataset: {CLEAN_DATA_FILE}")

        # --------------------------
        # EDA summary
        # --------------------------
        print_section("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
        print("Numeric Summary:")
        if numeric_cols:
            print(df[numeric_cols].describe().round(2).to_string())
        else:
            print("No numeric columns detected.")

        categorical_cols = [c for c in df.columns if df[c].dtype == "object"]
        if categorical_cols:
            print("\nTop categories (first 3 categorical columns):")
            for c in categorical_cols[:3]:
                print(f"\n{c}:")
                print(df[c].value_counts(dropna=False).head(5).to_string())

        # Business-facing insights container
        insights = []
        recommendations = []

        sns.set_theme(style="whitegrid")

        # --------------------------
        # Visualization 1: Bar Chart
        # --------------------------
        if "Product" in df.columns and "TotalPrice" in df.columns:
            revenue_by_product = (
                df.groupby("Product", as_index=False)["TotalPrice"].sum().sort_values("TotalPrice", ascending=False)
            )
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=revenue_by_product, x="Product", y="TotalPrice", ax=ax, color="#4C72B0")
            ax.set_title("Product Revenue Leaders Drive Overall Sales Performance")
            ax.set_xlabel("Product")
            ax.set_ylabel("Total Revenue")
            plt.xticks(rotation=25)
            save_chart(fig, "01_bar_revenue_by_product.png")

            top_product = revenue_by_product.iloc[0]
            insight = (
                f"Bar Chart Insight: {top_product['Product']} contributes the highest revenue "
                f"({top_product['TotalPrice']:.2f}). So What? Revenue concentration suggests product-level "
                f"prioritization can significantly impact business growth."
            )
            insights.append(insight)
            recommendations.append("Prioritize inventory and marketing budget for top revenue products.")
            print(insight)

        # --------------------------
        # Visualization 2: Line Chart
        # --------------------------
        if date_col and "TotalPrice" in df.columns:
            monthly = df[[date_col, "TotalPrice"]].dropna().copy()
            monthly["YearMonth"] = monthly[date_col].dt.to_period("M").astype(str)
            monthly_trend = monthly.groupby("YearMonth", as_index=False)["TotalPrice"].sum()

            fig, ax = plt.subplots(figsize=(11, 6))
            sns.lineplot(data=monthly_trend, x="YearMonth", y="TotalPrice", marker="o", ax=ax, color="#1f77b4")
            ax.set_title("Monthly Revenue Trend Reveals Demand Cycles")
            ax.set_xlabel("Month")
            ax.set_ylabel("Total Revenue")
            plt.xticks(rotation=45)
            save_chart(fig, "02_line_monthly_revenue_trend.png")

            first_value = monthly_trend["TotalPrice"].iloc[0]
            last_value = monthly_trend["TotalPrice"].iloc[-1]
            trend_direction = "increased" if last_value > first_value else "decreased"
            insight = (
                f"Line Chart Insight: Monthly revenue has {trend_direction} from {first_value:.2f} "
                f"to {last_value:.2f}. So What? Trend direction indicates whether current commercial strategy "
                f"is strengthening or weakening over time."
            )
            insights.append(insight)
            recommendations.append("Use monthly planning and campaigns around strong/weak months to smooth revenue.")
            print(insight)

        # --------------------------
        # Visualization 3: Pie Chart
        # --------------------------
        if "OrderStatus" in df.columns:
            status_counts = df["OrderStatus"].value_counts()
            if 2 <= len(status_counts) <= 6:
                fig, ax = plt.subplots(figsize=(8, 8))
                ax.pie(
                    status_counts.values,
                    labels=status_counts.index,
                    autopct="%1.1f%%",
                    startangle=140,
                    colors=sns.color_palette("pastel"),
                )
                ax.set_title("Order Status Mix Shows Fulfillment Effectiveness")
                save_chart(fig, "03_pie_order_status_share.png")

                dominant = status_counts.index[0]
                pct = (status_counts.iloc[0] / status_counts.sum()) * 100
                insight = (
                    f"Pie Chart Insight: {dominant} is the largest status segment ({pct:.1f}%). "
                    f"So What? Order lifecycle quality directly affects customer trust and repeat purchases."
                )
                insights.append(insight)
                recommendations.append("Reduce non-success statuses through process audits in logistics and support.")
                print(insight)

        # --------------------------
        # Visualization 4: Scatter Plot
        # --------------------------
        if "Quantity" in df.columns and "TotalPrice" in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.scatterplot(
                data=df,
                x="Quantity",
                y="TotalPrice",
                hue="OrderStatus" if "OrderStatus" in df.columns else None,
                alpha=0.7,
                ax=ax,
            )
            ax.set_title("Higher Quantity Orders Generally Produce Larger Transaction Values")
            ax.set_xlabel("Quantity")
            ax.set_ylabel("Total Price")
            save_chart(fig, "04_scatter_quantity_vs_totalprice.png")

            corr_val = df[["Quantity", "TotalPrice"]].corr().iloc[0, 1]
            insight = (
                f"Scatter Plot Insight: Quantity and TotalPrice correlation is {corr_val:.2f}. "
                f"So What? This relationship quantifies how basket size drives billing outcomes."
            )
            insights.append(insight)
            recommendations.append("Introduce bundled offers to lift quantities in low-ticket segments.")
            print(insight)

        # --------------------------
        # Visualization 5: Histogram
        # --------------------------
        if "TotalPrice" in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.histplot(df["TotalPrice"], bins=30, kde=True, color="#4C72B0", ax=ax)
            ax.set_title("Most Orders Cluster in Mid-Range Ticket Values")
            ax.set_xlabel("Total Price")
            ax.set_ylabel("Frequency")
            save_chart(fig, "05_hist_totalprice_distribution.png")

            q1 = df["TotalPrice"].quantile(0.25)
            q3 = df["TotalPrice"].quantile(0.75)
            insight = (
                f"Histogram Insight: 50% of order values lie between {q1:.2f} and {q3:.2f}. "
                f"So What? Mid-tier pricing dominates demand, guiding discount and upsell strategy."
            )
            insights.append(insight)
            recommendations.append("Design promotions around mid-tier customers while upselling premium buyers.")
            print(insight)

        # --------------------------
        # Visualization 6: Heatmap
        # --------------------------
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
            ax.set_title("Correlation Heatmap Highlights Key Numeric Relationships")
            save_chart(fig, "06_heatmap_numeric_correlation.png")

            flat_corr = corr_matrix.where(~np.eye(corr_matrix.shape[0], dtype=bool)).stack()
            if not flat_corr.empty:
                max_pair = flat_corr.abs().idxmax()
                max_val = flat_corr.loc[max_pair]
                insight = (
                    f"Heatmap Insight: Strongest numeric relationship is between {max_pair[0]} and {max_pair[1]} "
                    f"(corr={max_val:.2f}). So What? This helps prioritize drivers in forecasting and decision-making."
                )
                insights.append(insight)
                recommendations.append("Use strongest correlated drivers as primary features in future predictive models.")
                print(insight)

        # --------------------------
        # Visualization 7: Additional Chart (Box Plot)
        # --------------------------
        if "PaymentMethod" in df.columns and "TotalPrice" in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(data=df, x="PaymentMethod", y="TotalPrice", ax=ax, color="#55A868")
            ax.set_title("Payment Methods Show Different Spend Distributions and Outliers")
            ax.set_xlabel("Payment Method")
            ax.set_ylabel("Total Price")
            plt.xticks(rotation=20)
            save_chart(fig, "07_boxplot_totalprice_by_paymentmethod.png")

            payment_avg = df.groupby("PaymentMethod")["TotalPrice"].mean().sort_values(ascending=False)
            top_payment = payment_avg.index[0]
            insight = (
                f"Additional Chart Insight: {top_payment} has the highest average order value "
                f"({payment_avg.iloc[0]:.2f}). So What? Payment behavior can be used to segment high-value customers."
            )
            insights.append(insight)
            recommendations.append("Create payment-method-specific offers for high-value transaction segments.")
            print(insight)

        # --------------------------
        # Final executive summary
        # --------------------------
        print_section("STEP 3: EXECUTIVE INSIGHTS & BUSINESS RECOMMENDATIONS")
        for i, item in enumerate(insights, start=1):
            print(f"{i}. {item}")

        print("\nBusiness Recommendations:")
        unique_recommendations = list(dict.fromkeys(recommendations))
        for i, rec in enumerate(unique_recommendations, start=1):
            print(f"{i}. {rec}")

        # Save insights to file
        report_lines = [
            "PROJECT-4 INSIGHTS AND RECOMMENDATIONS",
            "-" * 60,
            f"Input File: {INPUT_FILE}",
            f"Original Rows: {original_rows}",
            f"Duplicate Rows Removed: {duplicate_rows_removed}",
            f"Initial Missing Values: {original_missing}",
            f"Final Missing Values: {final_missing}",
            "",
            "KEY INSIGHTS:",
        ]
        report_lines.extend([f"- {x}" for x in insights])
        report_lines.append("")
        report_lines.append("BUSINESS RECOMMENDATIONS:")
        report_lines.extend([f"- {x}" for x in unique_recommendations])
        INSIGHTS_FILE.write_text("\n".join(report_lines), encoding="utf-8")

        print(f"\nSaved insight report: {INSIGHTS_FILE}")
        print(f"All charts saved in: {CHARTS_DIR}")
        if SHOW_CHART_POPUPS:
            print("\nChart windows are open. Close them to finish the script.")
            plt.show()
        print_section("PROJECT-4 COMPLETED SUCCESSFULLY")

    except FileNotFoundError:
        print(f"ERROR: Dataset file not found at {INPUT_FILE}")
    except PermissionError:
        print("ERROR: Permission denied while reading/writing files.")
    except Exception as exc:
        print(f"ERROR: Unexpected issue occurred -> {exc}")


if __name__ == "__main__":
    main()


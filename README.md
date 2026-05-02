# E-commerce Customer Behavior Intelligence

## Project Overview
A data analytics project analyzing 541,909 transactions from a real UK 
e-commerce company to uncover customer behavior patterns, revenue trends, 
and actionable business insights.

## Key Business Insights
- Total Revenue Analyzed: £8,911,407.90
- Total Customers Segmented: 4,338
- Top Market: United Kingdom (82% of revenue)
- Peak Period: November 2011 (£1,161,817 revenue)
- Top 934 Champion clients generate £6.2M — 70% of total revenue

## Analysis Performed

### 1. Data Cleaning and Preprocessing
- Handled 135,080 missing CustomerIDs
- Removed invalid transactions (negative quantities and prices)
- Reduced dataset from 541,909 to 397,884 clean records
- Feature engineering (TotalPrice, Month, DayOfWeek)

### 2. Sales Performance Analysis
- Monthly revenue trends
- Top 10 countries by revenue
- Best performing days of the week
- Top 10 products by revenue

### 3. RFM Customer Segmentation
| Segment | Customers | Revenue |
|---------|-----------|---------|
| Champions | 934 | £6,255,336 |
| Loyal Customers | 1,008 | £1,408,629 |
| Potential Loyalists | 1,092 | £882,612 |
| At Risk | 759 | £259,877 |
| Lost Customers | 545 | £104,950 |

### 4. Cohort Retention Analysis
- Monthly cohort tracking
- Customer retention rate visualization
- Lifetime value patterns

## Business Recommendations
1. Retain Champion customers with a dedicated loyalty program
2. Re-engage the 759 at-risk customers with targeted campaigns
3. Capitalize on the November peak period for seasonal campaigns
4. Expand into international markets beyond the UK
5. Increase average basket value (currently £480.87) through cross-selling

## Technologies Used
- Python (pandas, numpy, matplotlib, seaborn, scikit-learn)
- Jupyter Notebook
- ETL pipeline and data cleaning
- RFM scoring and customer segmentation
- Data visualization (dashboards, heatmaps, cohort analysis)

## Project Structure
ecommerce_analytics/
│
├── data/
│   ├── data.csv
│   ├── data_cleaned.csv
│   └── rfm_analysis.csv
│
├── notebooks/
│   └── analysis.ipynb
│
├── visuals/
│   ├── sales_dashboard.png
│   ├── rfm_analysis.png
│   └── cohort_analysis.png
│
└── README.md
## Dataset
- Source: UCI ML Repository - Online Retail Dataset
- Period: December 2010 - December 2011
- Records: 541,909 transactions
- Features: 8 columns
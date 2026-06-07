# SMART-ANALYTICS-ASSISTANT-
# 🔬 Smart Analytics Tool

> **Automated CSV Intelligence** — Upload any CSV and get instant profiling, dynamic visualizations, outlier detection, and a data quality score.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.20+-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2+-150458?style=flat-square&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)

---

## 📌 Project Overview

**Smart Analytics Tool** is a production-grade, zero-configuration data profiling application built with Streamlit. It allows data scientists, analysts, and business users to upload any CSV file and immediately receive:

- Automated statistical profiling
- Dynamic interactive visualizations
- Missing value analysis with heatmaps
- Outlier detection via IQR method
- Smart plain-English insights
- A composite **Data Quality Score**
- Downloadable cleaned datasets and full text reports

No code required. Just upload and explore.

---

## ✨ Features

### 1. 📂 CSV Upload & Validation
- Drag-and-drop or browse file upload
- Automatic encoding detection (UTF-8 / Latin-1 fallback)
- Robust error handling with clear user messages
- Validates minimum row/column requirements

### 2. 📋 Dataset Preview
- Configurable **Head** and **Tail** preview (3–20 rows)
- Dataset **Shape** metrics (rows, columns, numerical, categorical)
- Full **Column Information** table: dtype, null count, unique count, sample value

### 3. ❓ Missing Value Analysis
- Per-column **missing count** and **missing %**
- Dataset-level completeness metrics
- **Horizontal bar chart** of missing distribution
- **Missing value heatmap** (row × column) for datasets ≤ 500 rows

### 4. 📊 Statistical Summary
- `describe()`-style **Numerical Summary** with added skewness, kurtosis, and CV%
- **Categorical Summary**: unique count, most frequent value, frequency %
- Color-gradient table for rapid scanning

### 5. 📈 Dynamic Visualizations

| Chart | Description |
|---|---|
| **Histogram** | Distribution with configurable bins |
| **Box Plot** | With optional categorical grouping |
| **Scatter Plot** | With optional color encoding |
| **Correlation Heatmap** | Diverging color scale, annotated values |
| **Bar Chart** | Top-N value counts for any categorical column |

All charts use an interactive dark theme with hover tooltips, zoom, and pan.

### 6. 💡 Smart Insights

Automatically computed and displayed in plain English:

- Dataset shape summary
- Missing value worst offender
- Duplicate row detection
- Strongest positive/negative correlation pair
- Most outlier-prone column
- Most skewed column + transformation suggestion
- High-cardinality column warnings
- **Data Quality Score (0–100)** via gauge chart

**Quality Score Formula:**
```
Score = Completeness×0.40 + OutlierHealth×0.30 + DuplicatePenalty×0.15 + SkewnessHealth×0.15
```

### 7. 📥 Export
- **Cleaned CSV**: deduplication + median/mode imputation + empty column removal
- **Text Report (.txt)**: full analysis report including all summaries and insights

---

## 🗂️ Project Structure

```
Smart-Analytics-Tool/
│
├── app.py              # Main Streamlit application (UI + chart rendering)
├── analyzer.py         # Core analytics engine (DataAnalyzer class)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── assets/
    └── screenshot.png  # App screenshot
```

### Architecture

```
┌─────────────────────────────────────────────┐
│                  app.py                      │
│  ┌──────────┐  ┌──────────────────────────┐ │
│  │ Sidebar  │  │       Tab System         │ │
│  │ Upload   │  │  Preview | Missing |     │ │
│  │ Settings │  │  Stats | Viz | Insights  │ │
│  └──────────┘  │  | Export               │ │
│                └──────────────────────────┘ │
└────────────────────┬────────────────────────┘
                     │ uses
┌────────────────────▼────────────────────────┐
│              analyzer.py                     │
│  DataAnalyzer class                          │
│  ├── Column classification                   │
│  ├── Missing value analysis                  │
│  ├── Statistical summaries                   │
│  ├── Correlation matrix                      │
│  ├── Outlier detection (IQR)                 │
│  ├── Smart insights generator                │
│  ├── Data quality scoring                    │
│  └── Export utilities (clean + report)       │
└─────────────────────────────────────────────┘
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/Smart-Analytics-Tool.git
cd Smart-Analytics-Tool

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🚀 Usage

1. **Launch** the app with `streamlit run app.py`
2. **Upload** your CSV using the sidebar uploader
3. Navigate through the **6 tabs**:
   - **Preview** — inspect head/tail, column info, and shape
   - **Missing Values** — identify and visualize gaps
   - **Statistics** — numerical and categorical profiling
   - **Visualizations** — explore with interactive charts
   - **Insights** — read auto-generated intelligence and quality score
   - **Export** — download cleaned dataset or full report

### Sidebar Controls
| Control | Description |
|---|---|
| File Uploader | Upload any `.csv` file |
| Preview rows slider | Adjust head/tail display (3–20) |
| Bar chart top-N slider | Control value count display (5–30) |

---

## 📸 Screenshots

> Add screenshots to `assets/screenshot.png` after launching the app.

**Upload & Preview Tab**
![Preview Tab](assets/screenshot.png)

---

## 🧪 Example Datasets

Test with any public CSV dataset:

| Dataset | Source |
|---|---|
| Titanic | [Kaggle](https://www.kaggle.com/c/titanic/data) |
| Iris | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris) |
| House Prices | [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) |
| World Happiness | [Kaggle](https://www.kaggle.com/unsdsn/world-happiness) |

---

## 🔧 Technology Stack

| Library | Version | Purpose |
|---|---|---|
| **Streamlit** | ≥ 1.32 | Web UI framework |
| **Pandas** | ≥ 2.2 | Data manipulation |
| **NumPy** | ≥ 1.26 | Numerical computing |
| **Plotly** | ≥ 5.20 | Interactive visualizations |
| **Matplotlib** | ≥ 3.8 | Static chart support |
| **SciPy** | ≥ 1.13 | Statistical functions |

---

## 🔮 Future Enhancements

| Feature | Priority | Description |
|---|---|---|
| **AI-Powered Insights** | High | LLM-generated narrative analysis (OpenAI/Anthropic) |
| **Multi-file comparison** | High | Upload two CSVs and diff them |
| **Time Series Detection** | High | Auto-detect datetime columns, plot trends |
| **Excel Support** | Medium | `.xlsx` / `.xls` upload support |
| **PDF Report Export** | Medium | Styled PDF with charts embedded |
| **Cluster Analysis** | Medium | K-Means and DBSCAN with auto-elbow |
| **Feature Importance** | Medium | Mutual information and SHAP values |
| **Database Connector** | Low | Connect directly to PostgreSQL/MySQL |
| **Streamlit Cloud Deploy** | Low | One-click deployment template |
| **Dark/Light theme toggle** | Low | User-selectable UI theme |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

Built with ❤️ by a Senior Python Developer & Data Scientist.

> *"Good data analysis starts with knowing your data. This tool makes that instant."*

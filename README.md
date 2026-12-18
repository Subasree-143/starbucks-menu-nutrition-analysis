
# Starbucks Data Science Project

## Project Overview

This project focuses on exploring and preprocessing Starbucks menu and nutritional data using Python and Tableau.

The objective is to understand the nutritional composition of Starbucks food and beverages, identify patterns in menu offerings, and prepare datasets for further statistical analysis and visualization.

## Project Objectives

- Explore Starbucks beverage and food menu data.
- Understand nutritional characteristics across menu categories.
- Clean and preprocess raw datasets.
- Handle missing values and duplicate records.
- Identify and handle numerical outliers.
- Transform categorical variables into numerical representations.
- Prepare datasets for statistical analysis and visualization.
- Develop Tableau visualizations to communicate findings.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Tableau

## Project Structure

```text
Starbucks-Data-Science/
│
├── data/
│   ├── raw/
│   │   ├── starbucks_drinkMenu_expanded.csv
│   │   ├── starbucks-menu-nutrition-drinks.csv
│   │   └── starbucks-menu-nutrition-food.csv
│   │
│   └── processed/
│       ├── starbucks_drinkMenu_cleaned.csv
│       ├── starbucks-menu-nutrition-drinks_cleaned.csv
│       └── starbucks-menu-nutrition-food_cleaned.csv
│
├── Python/
│   └── script.py
│
├── Visualisation/
│   └── Visualisation.twb
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description

The project uses three datasets:

### 1. Starbucks Expanded Drink Menu
Contains information about Starbucks beverages, including menu categories, serving sizes, ingredients, and nutritional information.

### 2. Starbucks Drink Nutrition
Contains nutritional information associated with Starbucks beverage menu items.

### 3. Starbucks Food Nutrition
Contains nutritional information associated with Starbucks food menu items.

## Data Science Workflow

### Step 1: Data Acquisition
Import the original Starbucks CSV datasets into Python using Pandas.

### Step 2: Data Preprocessing
- Standardize column names.
- Remove duplicate records.
- Handle missing values.
- Convert numerical columns into appropriate data types.
- Remove columns with excessive missing values.

### Step 3: Outlier Handling
Apply the Interquartile Range (IQR) method to identify and cap numerical outliers.

### Step 4: Missing Value Treatment
- Numerical columns: Median imputation.
- Categorical columns: Most frequent value imputation.

### Step 5: Feature Transformation
- Standardize numerical features.
- Apply one-hot encoding to categorical variables.
- Remove low-variance features.
- Identify highly correlated features.

### Step 6: Data Visualization
Use Tableau to explore menu characteristics and nutritional patterns.

## Python Implementation

### Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd Starbucks-Data-Science
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the Project

Execute the preprocessing script:

```bash
python Python/script.py
```

The script reads the raw datasets and saves the processed datasets in the `data/processed/` directory.

## Tableau Visualization

The Tableau workbook contains:

- Ingredient Analysis
- Menu Analysis
- Nutritional Analysis
- Preparation Analysis
- Dashboard 1

Open the `.twb` file using Tableau Desktop or Tableau Public.

If Tableau cannot locate the data source, reconnect it to the processed beverage CSV in `data/processed/`.

## Project Outcomes

The project establishes a reusable preprocessing workflow for Starbucks menu datasets and prepares transformed data for further exploration and visualization.

## Future Improvements

- Perform exploratory data analysis (EDA).
- Identify relationships between nutritional variables.
- Compare nutritional characteristics across beverage categories.
- Analyze calorie, sugar, and fat distributions.
- Develop statistical models to investigate nutritional patterns.
- Enhance Tableau dashboards with additional insights.

## License

No license has been assigned to this repository.

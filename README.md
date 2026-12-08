
# Student Performance Prediction

A Machine Learning project that analyzes students' academic data to predict their final grades, classify their performance levels, and discover patterns among students using clustering techniques.

## Project Overview

The goal of this project is to use Machine Learning techniques to understand and predict student academic performance based on different factors such as study habits, attendance, family background, and previous grades.

The project includes three main tasks:

- **Regression:** Predicting students' final grades.
- **Classification:** Categorizing students into Low, Medium, and High performance levels.
- **Clustering:** Grouping students based on similarities in their academic data.

## Dataset

The project uses the Student Performance Dataset, containing information about students' academic performance in Mathematics and Portuguese courses.

### Dataset Files

| File | Description |
|---|---|
| student-mat.csv | Original Mathematics dataset |
| student-por.csv | Original Portuguese dataset |
| clean_mat.csv | Cleaned Mathematics dataset |
| clean_por.csv | Cleaned Portuguese dataset |

## Data Preprocessing

The preprocessing stage includes:

- Handling missing values.
- Removing duplicate records.
- Encoding categorical features using mapping.
- Preparing features for Machine Learning algorithms.

## Machine Learning Algorithms

The project explores multiple Machine Learning algorithms for different tasks.

### Regression
- Linear Regression
- Decision Tree Regressor

### Classification
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

### Clustering
- K-Means Clustering

## Model Evaluation

**Regression:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

**Classification:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

**Clustering:**
- Clustering evaluation and interpretation.

## Feature Importance

Feature importance is analyzed to identify which factors have the greatest influence on students' academic performance.

## Project Structure

```text
Student-Performance-Prediction/
│
├── Dataset/
│   ├── Original/
│   └── Cleaned/
│
├── Notebook/
│   └── Student_Performance_Prediction_Final.ipynb
│
├── Report/
│   └── Student_Performance_Prediction_Report.pdf
│
├── Study/
│
├── requirements.txt
│
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/roma7176/Student-Performance-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Student-Performance-Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Notebook

Open `Student_Performance_Prediction_Final.ipynb` and run the cells in order.

## Project Deliverables

- Original and cleaned datasets.
- Jupyter Notebook containing the implementation.
- Final project report.
- Study materials.
- Requirements file.
- Streamlit application.

## Team Members

**Submitted to:** Dr. Mamdouh Farouk

| University ID | Student Name |
|---|---|
| 42510128 | جوي نشأت شفيق اسعد |
| 42510129 | ايه عبد المنعم احمد عبد الرحيم |
| 42510135 | ابانوب نص لمع يواقيم |
| 42510136 | رؤى أمجد أحمد عبد الفتاح |
| 42510140 | نادين عماد الدين شعبان عل |
| 42510142 | جهاد وائل خلف سالمه |
| 42510143 | ماري رأفت حسن |
| 42510144 | مريم إسماعيل عبد الناصر إسماعيل |
| 42510145 | أحمد مدكور بكر مدكور |
| 42510148 | روان أيمن سيد أحمد |

---

**Course:** Machine Learning

**Project:** Student Performance Prediction

**Academic Year:** 2026

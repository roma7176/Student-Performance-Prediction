# Student Performance Prediction

A Machine Learning project that analyzes students' academic data to predict final grades, classify academic performance, and discover patterns among students using clustering techniques.

## Live Demo

Try the deployed application:

**[Open Student Performance Prediction App](https://student-performance-prediction-8rez35sohbvawql9uxymhy.streamlit.app/)**

## GitHub Repository

[Student Performance Prediction – GitHub](https://github.com/roma7176/Student-Performance-Prediction)

---

## Project Overview

The goal of this project is to apply Machine Learning techniques to analyze student academic performance and understand the factors associated with their results.

The project uses student information such as study habits, attendance, family background, and previous grades to perform three main tasks:

- **Regression:** Predicting students' final grades.
- **Classification:** Categorizing students into Low, Medium, and High performance levels.
- **Clustering:** Grouping students based on similarities in their academic characteristics.

The project also explores feature importance to identify factors associated with academic performance.

## Dataset

The project uses the **Student Performance Dataset** from the UCI Machine Learning Repository.

The dataset contains student academic records from two Portuguese secondary schools, covering two subjects:

- Mathematics
- Portuguese Language

**Dataset Source:** [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)

### Dataset Files

| File | Description |
|---|---|
| `student-mat.csv` | Original Mathematics dataset |
| `student-por.csv` | Original Portuguese dataset |
| `clean_mat.csv` | Cleaned Mathematics dataset |
| `clean_por.csv` | Cleaned Portuguese dataset |

## Data Preprocessing

The preprocessing stage includes:

- Handling missing values.
- Removing duplicate records.
- Encoding categorical features using mapping.
- Preparing numerical features for Machine Learning algorithms.
- Scaling features when required by the algorithm.

## Machine Learning Algorithms

The project explores and compares multiple algorithms for different Machine Learning tasks.

### 1. Regression

Used to predict students' final grades.

Algorithms:
- Linear Regression
- Decision Tree Regressor

Evaluation Metrics:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

### 2. Classification

Used to classify students into three performance categories:

- Low
- Medium
- High

Algorithms:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 3. Clustering

Used to discover groups of students with similar academic characteristics without predefined labels.

Algorithm:
- K-Means Clustering

Evaluation:
- Silhouette Score
- Cluster Size Analysis
- Cluster Interpretation

### 4. Feature Analysis

Feature importance is explored to identify which student characteristics are associated with academic performance and to better understand the factors related to students' final grades.

## Streamlit Application

The project includes an interactive web application built using Streamlit.

The application allows users to explore the dataset and interact with the Machine Learning results through a graphical interface.

**Main Application:** [Launch the Live App](https://student-performance-prediction-8rez35sohbvawql9uxymhy.streamlit.app/)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit

## Project Structure

```text
## Project Structure

```text
Student-Performance-Prediction/
│
├── final/
│   ├── Datasets/
│   │   ├── Original Datasets/
│   │   └── Cleaned Datasets/
│   │
│   ├── Notebook/
│   ├── Study/
│   ├── Report/
│   ├── Presentation/
│   │
│   ├── student_performance_app/
│   │   ├── app.py
│   │   ├── pages/
│   │   ├── utils/
│   │   ├── assets/
│   │   ├── data/
│   │   └── requirements.txt
│   │
│   └── requirements.txt
│
└── README.md
```
```

## How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/roma7176/Student-Performance-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Student-Performance-Prediction
```

### 3. Install the Required Libraries

For the Streamlit application:

```bash
pip install -r final/student_performance_app/requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run final/student_performance_app/app.py
```

### 5. Access the Application

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Project Deliverables

- Original and cleaned datasets.
- Jupyter Notebook containing the Machine Learning implementation.
- Regression and Classification models.
- Clustering analysis and results.
- Feature analysis.
- Interactive Streamlit application.
- Final project report.
- Project presentation.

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


# 🚢 Multi-Model Ensemble for Noisy Data Classification
## Titanic Survival Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)
![Google Colab](https://img.shields.io/badge/Google-Colab-orange)
![Scikit Learn](https://img.shields.io/badge/Scikit-Learn-yellow)
![Accuracy](https://img.shields.io/badge/Accuracy-82.12%25-brightgreen)

## 📌 Project Overview

This project presents a comprehensive machine learning 
pipeline for classifying noisy real-world data using 
the Titanic Survival Dataset.

The primary objective is to predict passenger survival 
by implementing, evaluating, and comparing multiple 
supervised learning algorithms and an ensemble learning 
technique.

The project addresses real-world machine learning 
challenges, including missing values, outliers, 
irrelevant features, overfitting, and data noise.

## 🎯 Project Objectives

- Handle missing values and noisy observations.
- Perform feature selection and standardization.
- Develop three supervised learning classifiers.
- Implement Bagging Ensemble Learning.
- Evaluate models using 5-fold cross-validation.
- Compare accuracy, precision, recall, and F1-score.
- Analyze overfitting through pruning and regularization.
- Evaluate model robustness against additional noise.

## 📊 Dataset Description

The Titanic Survival Dataset contains information about 
891 passengers and 15 original features.

### Selected Features

| Feature | Description |
|---|---|
| pclass | Passenger ticket class |
| sex | Passenger gender |
| age | Passenger age |
| sibsp | Siblings and spouses aboard |
| parch | Parents and children aboard |
| fare | Passenger ticket fare |
| embarked | Port of embarkation |
| survived | Target variable |

### Target Variable

- 0: Passenger did not survive
- 1: Passenger survived

## ⚙️ Machine Learning Workflow

```mermaid
flowchart TD
    A[Dataset Collection] --> B[Exploratory Data Analysis]
    B --> C[Feature Selection]
    C --> D[Train-Test Split]
    D --> E[Preprocessing Pipeline]
    E --> F[Missing Value Imputation]
    F --> G[Outlier Treatment]
    G --> H[Encoding and Standardization]
    H --> I[Model Development]
    I --> J[Decision Tree]
    I --> K[Gaussian Naive Bayes]
    I --> L[Support Vector Machine]
    I --> M[Bagging Ensemble]
    J --> N[Five-Fold Cross-Validation]
    K --> N
    L --> N
    M --> N
    N --> O[Performance Evaluation]
    O --> P[Noise Robustness Analysis]
    P --> Q[Best Model Selection]
```

## 🧹 Data Preprocessing

The following preprocessing techniques were implemented:

| Technique | Purpose |
|---|---|
| Median Imputation | Handle missing numerical values |
| Mode Imputation | Handle missing categorical values |
| IQR Clipping | Limit extreme numerical values |
| One-Hot Encoding | Convert categorical features |
| StandardScaler | Standardize numerical features |
| Feature Selection | Remove unnecessary features |
| Stratified Splitting | Preserve class distribution |
| ML Pipeline | Prevent preprocessing data leakage |

The dataset was divided into 80% training data and 
20% independent testing data.

## 🤖 Implemented Machine Learning Models

### 1. Decision Tree

A supervised classification algorithm that generates 
decision rules based on feature characteristics.

Maximum depth, minimum leaf size, and cost-complexity 
pruning were applied to control overfitting.

### 2. Gaussian Naive Bayes

A probabilistic classification algorithm based on 
Bayes' theorem and Gaussian distribution assumptions.

### 3. Support Vector Machine (SVM)

An RBF-kernel classifier that identifies nonlinear 
decision boundaries between classes.

Regularization was applied using the C parameter.

### 4. Bagging Ensemble

An ensemble learning technique that combines 
100 decision trees trained on bootstrap samples 
to reduce variance and improve prediction stability.

## 📈 Five-Fold Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 80.20% | 80.11% | 64.86% | 71.43% |
| Naive Bayes | 77.81% | 69.59% | 76.20% | 72.60% |
| SVM | 81.74% | 81.14% | 68.47% | 74.13% |
| Bagging Ensemble | 80.62% | 80.83% | 65.19% | 72.08% |

## 🏆 Independent Test Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 77.65% | 80.85% | 55.07% | 65.52% |
| Naive Bayes | 75.98% | 67.57% | 72.46% | 69.93% |
| **SVM** | **82.12%** | **84.91%** | 65.22% | **73.77%** |
| Bagging Ensemble | 79.33% | 82.00% | 59.42% | 68.91% |

### Best Performing Model

Support Vector Machine achieved the highest 
cross-validation F1-score and independent test accuracy.

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | 82.12% |
| Test Precision | 84.91% |
| Test Recall | 65.22% |
| Test F1-Score | 73.77% |

## 🔬 Overfitting Analysis

| Model | Training Accuracy | Testing Accuracy | Accuracy Gap |
|---|---:|---:|---:|
| Unpruned Decision Tree | 98.31% | 80.45% | 17.87% |
| Pruned Decision Tree | 83.15% | 77.65% | 5.49% |
| Regularized SVM | 84.27% | 82.12% | 2.15% |
| Bagging Ensemble | 85.81% | 79.33% | 6.48% |

The unrestricted Decision Tree demonstrated substantial 
overfitting. Pruning reduced the training-testing 
accuracy gap, although its test accuracy also decreased.

SVM demonstrated the smallest accuracy gap and the 
highest test accuracy, indicating stronger 
generalization in this experiment.

## 🛡️ Noise Robustness Analysis

Additional missing age values and extreme fare values 
were introduced into a separate copy of the test dataset.

| Model | Original Accuracy | Noisy Accuracy | Accuracy Drop |
|---|---:|---:|---:|
| Decision Tree | 77.65% | 77.65% | 0.00% |
| Naive Bayes | 75.98% | 75.42% | 0.56% |
| SVM | 82.12% | 82.12% | 0.00% |
| Bagging Ensemble | 79.33% | 78.21% | 1.12% |

SVM maintained its original accuracy under the 
specific artificial noise conditions tested.

## 💡 Ensemble Learning Observations

Bagging improved test accuracy from 77.65% for the 
pruned Decision Tree to 79.33%.

However, it did not outperform SVM in this experiment.

These findings demonstrate that ensemble learning 
does not guarantee superior performance. Its 
effectiveness depends on dataset characteristics, 
base learners, noise, and model complexity.

## 📉 Visualizations

The Jupyter Notebook includes:

- Missing values heatmap
- Passenger survival distribution
- Outlier detection boxplots
- Model performance comparison chart
- Confusion matrices for all four models
- Training versus testing accuracy comparison
- Noise robustness comparison chart

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning implementation |

## 📁 Repository Structure

```text
Titanic-Survival-Classification/
│
├── Multi_Model_Ensemble_Noisy_Data_Classification.ipynb
├── Machine_Learning_Report.docx
└── README.md
```

## 🚀 How to Run the Project

1. Download the Jupyter Notebook from this repository.
2. Open Google Colab.
3. Upload the downloaded .ipynb file.
4. Select Runtime > Run all.
5. View the generated model evaluation results.
6. Analyze the visualizations and confusion matrices.

The Titanic dataset is loaded automatically using 
the Seaborn library. An internet connection is required 
when downloading the dataset for the first time.

## ✅ Conclusion

This project successfully demonstrates a complete 
machine learning pipeline for noisy real-world 
classification data.

Among the four evaluated models, Support Vector 
Machine achieved the strongest overall performance, 
with a test accuracy of 82.12% and an F1-score of 73.77%.

The experimental results highlight the importance 
of missing-value handling, outlier treatment, 
feature selection, standardization, cross-validation, 
pruning, regularization, and ensemble learning.

## 📚 Dataset Source

- Seaborn Titanic Dataset:
  https://github.com/mwaskom/seaborn-data

- Scikit-learn Documentation:
  https://scikit-learn.org/

## 🎓 Academic Information

**Assignment:** Complex Computing Problem

**CLO:** CLO-2

**Graduate Attribute:** GA-5

**Knowledge Level:** C5

**Project Category:** Machine Learning and Ensemble Learning

---

⭐ Developed as an academic machine learning project
to explore classification, ensemble learning, and
robustness against noisy real-world data.

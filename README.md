# Edutech Solution Data Science Internship - Task 5

## Task

Task 5 ka topic hai **Logistic Regression**. PDF ke according Breast Cancer Dataset par ye steps complete karne the:

- Binary classification problem solve karna
- Model train karna
- Test set par classes predict karna
- Accuracy evaluate karna
- Classification report generate karna
- Trained model details submit karna

## Dataset

Dataset file:

```text
data/breast_cancer.csv
```

Dataset breast cancer diagnosis classification ke liye banaya gaya hai. Har row ek patient/sample ko represent karti hai.

Target column:

```text
diagnosis
```

Class labels:

- `B` = benign
- `M` = malignant

Model ke liye target encoding:

- benign = `0`
- malignant = `1`

## Columns

| Column | Type | Meaning |
|---|---|---|
| patient_id | Integer | Unique sample ID |
| radius_mean | Numerical | Mean radius |
| texture_mean | Numerical | Mean texture |
| perimeter_mean | Numerical | Mean perimeter |
| area_mean | Numerical | Mean area |
| smoothness_mean | Numerical | Mean smoothness |
| compactness_mean | Numerical | Mean compactness |
| concavity_mean | Numerical | Mean concavity |
| diagnosis | Categorical | Benign or malignant |

## Files

```text
README.md
logistic_regression_breast_cancer.py
requirements.txt
data/breast_cancer.csv
outputs/predictions_report.csv
outputs/trained_model_summary.json
outputs/classification_report.txt
outputs/task5_logistic_regression_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/breast_cancer.csv")
```

This loads the Breast Cancer dataset into a Pandas DataFrame.

### 2. Converted Target Into Binary Values

```python
df["diagnosis_binary"] = df["diagnosis"].map({"B": 0, "M": 1})
```

Logistic regression needs numeric target values, so benign was converted to `0` and malignant to `1`.

### 3. Selected Features And Target

Features:

```text
radius_mean
texture_mean
perimeter_mean
area_mean
smoothness_mean
compactness_mean
concavity_mean
```

Target:

```text
diagnosis_binary
```

### 4. Checked Missing Values

```python
df.isnull().sum()
```

This checks whether any column contains missing values. The dataset has no missing values.

### 5. Checked Class Distribution

```python
df["diagnosis"].value_counts()
```

This helps verify the number of benign and malignant samples.

### 6. Split Data Into Train And Test Sets

The dataset was split into:

- 80% training data
- 20% testing data

Training data is used to train the logistic regression model. Testing data is used to evaluate how well the model performs on unseen records.

### 7. Trained Logistic Regression Model

The script first tries to use Scikit-learn:

```python
from sklearn.linear_model import LogisticRegression
```

If Scikit-learn is not installed, the script uses a NumPy gradient-descent fallback. This keeps the submission runnable in this local environment.

### 8. Predicted Classes

The model predicts malignant probability using the sigmoid function. If probability is greater than or equal to `0.5`, the predicted class is malignant. Otherwise it is benign.

Prediction output:

```text
outputs/predictions_report.csv
```

This file includes:

- actual class
- predicted class
- malignant probability

### 9. Evaluated Accuracy

Accuracy formula:

```text
accuracy = correct predictions / total predictions
```

Accuracy tells how many test records were classified correctly.

### 10. Generated Classification Report

Classification report output:

```text
outputs/classification_report.txt
```

It includes:

- precision
- recall
- f1-score
- support
- accuracy

## Key Analysis Summary

- This is a binary classification task.
- `diagnosis` is the target column.
- Benign and malignant classes are converted to `0` and `1`.
- Logistic regression predicts the probability of malignant diagnosis.
- Features like radius, perimeter, area, compactness, and concavity help separate benign and malignant samples.
- Accuracy, precision, recall, and F1-score are used to evaluate classification performance.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python logistic_regression_breast_cancer.py
```

Generated outputs:

```text
outputs/predictions_report.csv
outputs/trained_model_summary.json
outputs/classification_report.txt
outputs/task5_logistic_regression_report.txt
```

## Interview Questions And Answers

### 1. What is classification?

Classification is a supervised machine learning technique used to predict categories or class labels.

Examples:

- spam or not spam
- pass or fail
- benign or malignant
- customer will churn or not churn

In classification, the target variable is categorical.

In this task:

- Input features are cancer cell measurements
- Target is diagnosis
- Classes are benign and malignant

Because there are only two classes, this is a binary classification problem.

### 2. Explain the Sigmoid function.

The sigmoid function converts any real number into a value between `0` and `1`.

Formula:

```text
sigmoid(z) = 1 / (1 + e^(-z))
```

In logistic regression, sigmoid is used to convert the linear model output into a probability.

Example:

- sigmoid output = `0.82`
- This means the model estimates an 82% probability for the positive class

For binary classification:

- probability >= 0.5 means class `1`
- probability < 0.5 means class `0`

In this task:

- class `0` = benign
- class `1` = malignant

### 3. What is logistic regression?

Logistic regression is a classification algorithm used for predicting class probabilities.

Despite the name regression, it is mainly used for classification. It uses a linear equation followed by the sigmoid function.

Output is a probability, and then a threshold is applied to decide the class.

### 4. What is accuracy?

Accuracy is the ratio of correct predictions to total predictions.

Formula:

```text
accuracy = correct predictions / total predictions
```

Accuracy is useful when classes are balanced. If classes are highly imbalanced, precision, recall, and F1-score should also be checked.

### 5. What are precision and recall?

Precision tells how many predicted positives are actually positive.

Recall tells how many actual positives were correctly identified.

In medical diagnosis, recall is very important because missing a malignant case can be risky.

## Submission Notes

Create a new GitHub repository for Task 5 and upload:

- `README.md`
- `logistic_regression_breast_cancer.py`
- `requirements.txt`
- `data/breast_cancer.csv`
- `outputs/predictions_report.csv`
- `outputs/trained_model_summary.json`
- `outputs/classification_report.txt`
- `outputs/task5_logistic_regression_report.txt`

Then paste the GitHub repository link in the given Google Form.

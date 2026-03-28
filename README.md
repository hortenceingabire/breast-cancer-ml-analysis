# Breast Cancer Prediction using Machine Learning

## Description
This project applies multiple machine learning models to classify breast tumors as **malignant** or **benign** using the **Breast Cancer Wisconsin dataset** from `sklearn`.

This work serves as a baseline for future extensions using deep learning models and metaheuristic-based feature selection techniques.

The project demonstrates the full pipeline including **data preprocessing, model training, evaluation, and visualization**, as well as comparison between different algorithms.


## Dataset
The Breast Cancer Wisconsin dataset is obtained from the `sklearn.datasets` library and contains features computed from digitized images of fine needle aspirates (FNA) of breast masses.


## Models Used
- Random Forest (RF)
- Logistic Regression (LR)
- Support Vector Machine (SVM)


## Results

### Model Accuracy Comparison
![Accuracy](images/accuracy_comparison.png)

### Confusion Matrices
![Confusion](images/confusion_matrices.png)

### ROC Curve Comparison
![ROC](images/roc_curve.png)

### Feature Importance (Random Forest)
![Feature Importance](images/feature_importance.png)

### Correlation Heatmap
![Heatmap](images/correlation_heatmap.png)

### Model Comparison Table
The metrics for each model (Accuracy, Precision, Recall, F1-score) are saved in [`images/model_comparison.csv`](images/model_comparison.csv).


## Key Insight
The comparison highlights differences in model performance, demonstrating the importance of model selection and evaluation in medical diagnosis tasks.


## Techniques
- Data preprocessing
- Feature analysis
- Model training and evaluation
- Performance comparison using multiple metrics


## Tools & Libraries
- Python
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn


## Files
| File | Description |
|------|-------------|
| `main.py` | Python script for loading data, training models, evaluating performance, and generating plots |
| `analysis.ipynb` | Jupyter Notebook version of the analysis |
| `breast_cancer_data.csv` | Dataset used for analysis |
| `images/` | Folder containing all generated plots and model comparison CSV |


## Author
Hortence Ingabire

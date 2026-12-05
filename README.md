# Telco Customer Churn Analysis Using Machine Learning

An end-to-end machine learning project that explores customer behavior through **K-Means Clustering** and predicts customer churn using **Random Forest Classification**.

## Project Overview

Customer churn is one of the key challenges faced by telecommunications companies. Understanding customer characteristics and identifying customers who are likely to leave can help businesses develop more effective customer retention strategies.

This project applies two machine learning approaches to the Telco Customer Churn dataset:

- **K-Means Clustering:** Groups customers into segments based on their characteristics and service usage patterns.
- **Random Forest Classification:** Predicts whether a customer is likely to churn based on historical customer data.

The goal is to gain insights into customer segments, identify potential churn customers, and provide data-driven business recommendations.

## Project Objectives

- Explore customer characteristics and service usage patterns.
- Identify customer segments using K-Means Clustering.
- Develop a churn prediction model using Random Forest.
- Evaluate model performance using appropriate evaluation metrics.
- Identify important features related to churn prediction.
- Provide business recommendations based on the analysis results.

## Dataset

The project uses the **Telco Customer Churn** dataset, which contains customer demographic information, subscribed services, account information, and churn status.

| Dataset Information | Description |
|---|---|
| Total Records | 7,043 |
| Total Features | 21 |
| Target Variable | `Churn` |
| Data Types | Numerical and Categorical |

Some of the features used in the analysis include:

- `tenure`
- `MonthlyCharges`
- `TotalCharges`
- `Contract`
- `InternetService`
- `PaymentMethod`
- `SeniorCitizen`

## Project Workflow

The project follows these main steps:

1. Data Loading
2. Data Understanding
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis (EDA)
5. Data Splitting (80:20)
6. Model Implementation
7. Model Evaluation
8. Result Interpretation
9. Business Recommendations

## 1. Customer Segmentation Using K-Means Clustering

K-Means Clustering is used to group customers based on similarities in their characteristics and subscribed services.

### Methodology

- Select relevant numerical and categorical features.
- Handle missing values and perform feature preprocessing.
- Apply scaling to numerical features and one-hot encoding to categorical features.
- Split the data into training and testing sets using an 80:20 ratio.
- Determine the number of clusters using the Elbow Method and Silhouette Score.
- Train the K-Means model and evaluate the clustering results.

### Model Results

The analysis selected **4 clusters** as the final number of customer segments.

| Evaluation Metric | Result |
|---|---:|
| Number of Clusters | 4 |
| Training Silhouette Score | 0.279 |

The clustering results provide an overview of different customer groups based on their service usage and account characteristics.

One notable finding is that the **new high-cost fiber customer segment** has a churn rate of **56.3%**, indicating a group that may require greater attention in customer retention strategies.

### Visualizations

**Elbow Method and Silhouette Score**

![Elbow Method and Silhouette Score](images/kmeans_elbow_silhouette.png)

**Customer Cluster Profiles**

![Cluster Profiles](images/kmeans_cluster_profile.png)

**PCA Visualization - Training Data**

![PCA Training](images/kmeans_pca_clusters_train.png)

**PCA Visualization - Testing Data**

![PCA Testing](images/kmeans_pca_clusters_test.png)

## 2. Customer Churn Prediction Using Random Forest

Random Forest Classification is implemented to predict customer churn based on customer characteristics and subscribed services.

### Methodology

- Define `Churn` as the target variable.
- Perform data preprocessing, including missing value handling and one-hot encoding.
- Split the dataset into training and testing sets using an 80:20 stratified split.
- Build a Random Forest classification pipeline.
- Perform hyperparameter tuning using Stratified 5-Fold Cross-Validation on the training data.
- Evaluate model performance using classification metrics and ROC/Precision-Recall curves.

### Model Results

The tuned Random Forest model achieved the following results on the test set:

| Evaluation Metric | Score |
|---|---:|
| Recall (Churn) | 0.794 |
| ROC-AUC | 0.845 |
| PR-AUC | 0.653 |

The model achieved a churn recall of **79.4%**, meaning it successfully identified approximately 79.4% of actual churn customers in the test set.

Feature importance analysis also highlights the contribution of customer-related features to the model's predictions. Features such as `Contract` and `tenure` are among the most informative features.

### Visualizations

**Confusion Matrix**

![Confusion Matrix](images/random_forest_confusion_matrix.png)

**ROC Curve and Precision-Recall Curve**

![ROC and Precision-Recall Curves](images/random_forest_roc_pr_curves.png)

**Feature Importance**

![Feature Importance](images/random_forest_feature_importance.png)

## Business Recommendations

Based on the clustering and classification results, several recommendations can be considered:

- **Customer Retention:** Prioritize customers in the high-cost fiber segment due to its relatively high churn rate.
- **Contract Strategy:** Consider offering suitable long-term contract options to customers who may be more likely to leave.
- **Customer Engagement:** Develop targeted retention campaigns based on customer segments and predicted churn risk.
- **Service Improvement:** Evaluate customer needs and service quality, particularly for segments with higher churn rates.
- **Data-Driven Decisions:** Use churn predictions as a supporting tool to help prioritize customer retention efforts.

These recommendations should be further evaluated through business experiments before implementation.

## Project Structure

```text
telco-customer-churn-analysis/
│
├── codes/
│   ├── kmeans_clustering.ipynb
│   └── random_forest_classification.ipynb
│
├── dataset/
│   └── telco_churn.csv
│
├── images/
│   ├── kmeans_elbow_silhouette.png
│   ├── kmeans_cluster_profile.png
│   ├── kmeans_pca_clusters_train.png
│   ├── kmeans_pca_clusters_test.png
│   ├── random_forest_confusion_matrix.png
│   ├── random_forest_roc_pr_curves.png
│   └── random_forest_feature_importance.png
│
├── .gitignore
├── LICENSE
└── README.md
```

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Google Colab
- Git and GitHub

## Limitations

- The clustering Silhouette Score indicates that some customer segments may still overlap.
- The classification model can still produce false positive and false negative predictions.
- Model performance may vary when applied to different customer populations or future datasets.
- Feature importance indicates predictive contribution, not a causal relationship.

## Conclusion

This project demonstrates how unsupervised and supervised machine learning can complement each other in customer analytics.

K-Means Clustering provides insights into customer segmentation, while Random Forest Classification helps identify customers who are more likely to churn.

Combining both approaches can support more targeted customer retention strategies and data-driven business decisions.

---

**Author:** [Dewangga](https://github.com/dew4ngg4)

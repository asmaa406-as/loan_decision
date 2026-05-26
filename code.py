import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix,roc_auc_score, roc_curve
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os


#========================= [DATA EXPLORATION] =========================#
#========================= Load Data =========================#

df = pd.read_csv("Loan_approval.csv")


#========================= 1. Describe Data =========================#

print("=" * 60)
print("1. DESCRIBE DATA")
print("=" * 60)
print(df.describe())

#========================= 2. Find Missing Values =========================#

print("\n" + "=" * 60)
print("2. MISSING VALUES")
print("=" * 60)
print(df.isna().sum())

#========================= 3. Balanced or Imbalanced? =========================#

print("\n" + "=" * 60)
print("3. BALANCED OR IMBALANCED?")
print("=" * 60)
print(df['loan_decision'].value_counts())

#========================= 4. Size & Types =========================#

print("=" * 60)
print("4. SIZE & TYPES")
print("=" * 60)
print("Shape:", df.shape)
print()
print(df.dtypes)

#========================= 5. Number of Distinct Values for Each Attribute =========================#

print("\n" + "=" * 60)
print("5. DISTINCT VALUES PER ATTRIBUTE")
print("=" * 60)
print(df.nunique())


#========================= [DATA VISUALISATION] =========================#

sns.set(style="whitegrid")

print("\n" + "=" * 60)
print("DATA VISUALISATION")
print("=" * 60)

# 1. Line Plot
plt.figure(figsize=(10, 6))
sns.lineplot(x=df['credit_score'], y=df['monthly_income'], hue=df['loan_decision'])
plt.title("Line Plot — Credit Score vs Monthly Income (by Loan Decision)")
plt.xlabel("Credit Score")
plt.ylabel("Monthly Income")
plt.legend(title="Loan Decision")
plt.savefig("line_plot.png")
plt.show()

# 2. Scatter Plot
plt.figure(figsize=(10, 6))
sns.scatterplot(x=df['credit_score'], y=df['monthly_income'],
                hue=df['loan_decision'], alpha=0.7, s=60)
plt.title("Scatter Plot — Credit Score vs Monthly Income (by Loan Decision)")
plt.xlabel("Credit Score")
plt.ylabel("Monthly Income")
plt.savefig("scatter_plot.png")
plt.show()

# 3. Boxplots
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.boxplot(x=df['loan_decision'], y=df['credit_score'])
plt.title("Boxplot — Credit Score by Loan Decision")

plt.subplot(2, 2, 2)
sns.boxplot(x=df['loan_decision'], y=df['monthly_income'])
plt.title("Boxplot — Monthly Income by Loan Decision")

plt.subplot(2, 2, 3)
sns.boxplot(x=df['loan_decision'], y=df['age'])
plt.title("Boxplot — Age by Loan Decision")

plt.subplot(2, 2, 4)
sns.boxplot(x=df['loan_decision'], y=df['debt_to_income'])
plt.title("Boxplot — Debt to Income by Loan Decision")

plt.tight_layout()
plt.savefig("boxplots.png")
plt.show()

# 4. Histograms
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.hist(df['age'][~np.isnan(df['age'])], bins=15, color='skyblue', edgecolor='black')
plt.title("Histogram — Age Distribution")
plt.xlabel("Age")

plt.subplot(2, 2, 2)
plt.hist(df['monthly_income'][~np.isnan(df['monthly_income'])], bins=15, color='lightgreen', edgecolor='black')
plt.title("Histogram — Monthly Income Distribution")
plt.xlabel("Monthly Income")

plt.subplot(2, 2, 3)
plt.hist(df['credit_score'][~np.isnan(df['credit_score'])], bins=15, color='salmon', edgecolor='black')
plt.title("Histogram — Credit Score Distribution")
plt.xlabel("Credit Score")

plt.subplot(2, 2, 4)
sns.countplot(x=df['loan_decision'])
plt.title("Count Plot — Loan Decision Distribution")
plt.xlabel("Loan Decision")

plt.tight_layout()
plt.savefig("histograms_and_countplot.png")
plt.show()

# 5. Heatmap
plt.figure(figsize=(12, 8))
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title("Heatmap — Correlation Matrix")
plt.savefig("heatmap.png")
plt.show()


#========================= [DATA PREPROCESSING] =========================#

#========================= 1. Drop Unnecessary Column =========================#

df = df.drop(columns=['applicant_id'])

#========================= 2. Standardize Labels =========================#

df['gender'] = df['gender'].str.lower().str.strip()
df['gender'] = df['gender'].replace({'m': 'male', 'f': 'female'})

df['previous_default'] = df['previous_default'].str.lower().str.strip()
df['previous_default'] = df['previous_default'].replace({'y': 'yes', 'n': 'no'})

df['education'] = df['education'].str.lower().str.strip()

print("=" * 60)
print("1. DATA AFTER STANDARDIZATION")
print("=" * 60)
print(df)

#========================= Outlier Handling (IQR Clipping) =========================#

num_cols_out = ['age', 'monthly_income', 'loan_amount', 'credit_score',
                'debt_to_income', 'num_dependents', 'bank_account_years']

print("\n" + "=" * 60)
print("OUTLIERS REPORT")
print("=" * 60)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols_out):
    Q1    = df[col].quantile(0.25)
    Q3    = df[col].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers     = df[(df[col] < lower) | (df[col] > upper)]
    non_outliers = df[(df[col] >= lower) & (df[col] <= upper)]

    print(f"{col}: {len(outliers)} outlier(s) → values: {outliers[col].values}")

    axes[i].scatter(non_outliers.index, non_outliers[col], color='steelblue', s=20, label='Normal')
    axes[i].scatter(outliers.index, outliers[col], color='red', s=60, marker='X', label='Outlier')
    axes[i].axhline(upper, color='orange', linestyle='--', linewidth=1, label='Upper fence')
    axes[i].axhline(lower, color='orange', linestyle='--', linewidth=1, label='Lower fence')
    axes[i].set_title(col)
    axes[i].legend(fontsize=7)

axes[-1].set_visible(False)
plt.suptitle("Outlier Detection per Column", fontsize=14)
plt.tight_layout()
plt.savefig("outliers.png")
plt.show()

for col in num_cols_out:
    Q1    = df[col].quantile(0.25)
    Q3    = df[col].quantile(0.75)
    IQR   = Q3 - Q1
    df[col] = df[col].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)

#========================= 3. Separate X and y =========================#

X = df.drop(columns=['loan_decision'])
y = df['loan_decision']

#========================= 4. Handle Missing Values =========================#

num_cols = ['age', 'monthly_income', 'loan_amount',
            'credit_score', 'debt_to_income',
            'num_dependents', 'bank_account_years']

cat_cols = ['gender', 'employment_status', 'education',
            'marital_status', 'previous_default', 'city']

imputer = ColumnTransformer(transformers=[
    ('num', SimpleImputer(strategy='median'),        num_cols),
    ('cat', SimpleImputer(strategy='most_frequent'), cat_cols)
])

df2 = pd.DataFrame(imputer.fit_transform(X), columns=num_cols + cat_cols)

print("=" * 60)
print("2. DATA AFTER HANDLING MISSING VALUES")
print("=" * 60)
print(df2.isna().sum())

#========================= 5. Encoding =========================#

ct = ColumnTransformer(
    [('encoder', OneHotEncoder(sparse_output=False), cat_cols)],
    remainder='passthrough'
)
X = pd.DataFrame(ct.fit_transform(df2))

# LabelEncoder على الـ Target
le = LabelEncoder()
y = le.fit_transform(y)   # Approved=0, Rejected=1

#========================= Train Test Split =========================#

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

#========================= 6. Scaling =========================#

# Standard Scaler
st = StandardScaler()
X_train_standard = pd.DataFrame(st.fit_transform(X_train))
X_test_standard  = pd.DataFrame(st.transform(X_test))
print("Standard Scaler — first 3 rows:")
print(X_train_standard.head(3))

# MinMax Scaler
scaler = MinMaxScaler()
X_train_minmax = pd.DataFrame(scaler.fit_transform(X_train))
X_test_minmax  = pd.DataFrame(scaler.transform(X_test))
print("\nMinMax Scaler — first 3 rows:")
print(X_train_minmax.head(3))

# اختيار Standard Scaler
X_train_final = X_train_standard
X_test_final  = X_test_standard

print("=" * 60)
print("3. STANDARD SCALING")
print("=" * 60)
print("\nX_train shape:", X_train_final.shape)
print("X_test shape :", X_test_final.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)

#========================= Imbalanced Data =========================#

print("=" * 60)
print("BEFORE SAMPLING")
print("=" * 60)
print(Counter(map(int, y_train)))

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_final, y_train)

print("\n" + "=" * 60)
print("AFTER SMOTE (Oversampling)")
print("=" * 60)
print(Counter(map(int, y_train_balanced)))

#========================= PCA =========================#

print("\n" + "=" * 60)
print("PCA")
print("=" * 60)

pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_final)
X_test_pca  = pca.transform(X_test_final)

print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance kept     :", pca.explained_variance_ratio_.sum().round(3))

pca_df = pd.DataFrame(X_train_pca, columns=['PC1', 'PC2'])
pca_df['loan_decision'] = y_train

sns.scatterplot(x='PC1', y='PC2', hue='loan_decision', data=pca_df)
plt.title("PCA — Scatter Plot (PC1 vs PC2)")
plt.savefig("pca_scatter.png")
plt.show()

print("\nX_train after PCA shape:", X_train_pca.shape)
print("X_test  after PCA shape:", X_test_pca.shape)

#========================= عرض الداتا النهائية =========================#

print("\n" + "=" * 60)
print("FINAL PREPROCESSED DATA (TRAIN SET)")
print("=" * 60)

final_train_df = pd.DataFrame(X_train_balanced)
final_train_df['loan_decision'] = y_train_balanced

print(final_train_df)
print("\nShape of final training data:", final_train_df.shape)


#========================= CLASSIFICATION =========================#

#========================= 1. Logistic Regression =========================#

print("\n" + "=" * 60)
print("1. LOGISTIC REGRESSION MODEL")
print("=" * 60)

log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_balanced, y_train_balanced)

y_pred_logreg = log_reg.predict(X_test_final)

print("Accuracy Score:", accuracy_score(y_test, y_pred_logreg))
print("\nClassification Report:\n", classification_report(y_test, y_pred_logreg))

cm_logreg = confusion_matrix(y_test, y_pred_logreg)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_logreg, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix_logreg.png")
plt.show()

mse = mean_squared_error(y_test, y_pred_logreg)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred_logreg)
print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
#========================= ROC Curve & AUC Score =========================#
y_prob = log_reg.predict_proba(X_test_final)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.show()
#========================= 2. Decision Tree =========================#

print("\n" + "=" * 60)
print("2. DECISION TREE MODEL")
print("=" * 60)

dt = DecisionTreeClassifier(random_state=42, max_depth=5)
dt.fit(X_train_balanced, y_train_balanced)

y_pred_dt = dt.predict(X_test_final)

print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_dt))
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred_dt))

cm_dt = confusion_matrix(y_test, y_pred_dt)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Oranges")   
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.savefig("confusion_matrix_dt.png")
plt.show()

mse = mean_squared_error(y_test, y_pred_dt)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred_dt)
print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)

# رسم شجرة القرار
plt.figure(figsize=(20, 10))
plot_tree(
    dt,
    feature_names=[str(c) for c in X_train_balanced.columns],  
    class_names=le.classes_,
    filled=True,
    rounded=True
)
plt.title("Decision Tree")
plt.savefig("decision_tree.png")
plt.show()


#========================= 3. KNN =========================#

print("\n" + "=" * 60)
print("3. KNN MODEL")
print("=" * 60)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_balanced, y_train_balanced)

y_pred_knn = knn.predict(X_test_final)   

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("\nKNN Classification Report:\n", classification_report(y_test, y_pred_knn))

cm_knn = confusion_matrix(y_test, y_pred_knn)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - KNN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix_knn.png")
plt.show()

mse = mean_squared_error(y_test, y_pred_knn)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred_knn)
print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)

# Best K Value Visualization
accuracy_scores = []
for k in range(1, 21):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_balanced, y_train_balanced)  
    pred = model.predict(X_test_final)
    accuracy_scores.append(accuracy_score(y_test, pred))

plt.figure(figsize=(8, 5))
plt.plot(range(1, 21), accuracy_scores, marker='o')
plt.title("Accuracy for Different K Values")
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.grid(True)
plt.savefig("knn_k_values.png")
plt.show()


#========================= [SAVE EVERYTHING] =========================#

print("\n" + "=" * 60)
print("SAVING MODELS & PREPROCESSORS")
print("=" * 60)

os.makedirs("saved_models", exist_ok=True)

joblib.dump(log_reg, "saved_models/logistic_regression.pkl")
joblib.dump(dt,      "saved_models/decision_tree.pkl")
joblib.dump(knn,     "saved_models/knn_model.pkl")
joblib.dump(le,      "saved_models/label_encoder.pkl")
joblib.dump(ct,      "saved_models/onehot_encoder.pkl")
joblib.dump(st,      "saved_models/standard_scaler.pkl")
joblib.dump((imputer, num_cols, cat_cols), "saved_models/imputer.pkl")

feature_names = X.columns.tolist() if hasattr(X, 'columns') else list(range(X.shape[1]))
joblib.dump(feature_names, "saved_models/feature_names.pkl")

import json

# حساب النتايج
results = {
    "logistic_regression": {
        "accuracy": round(accuracy_score(y_test, y_pred_logreg), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_logreg).tolist(),
        "roc_auc": round(roc_auc_score(y_test, log_reg.predict_proba(X_test_final)[:, 1]), 4),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    },
    "decision_tree": {
        "accuracy": round(accuracy_score(y_test, y_pred_dt), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_dt).tolist(),
    },
    "knn": {
        "accuracy": round(accuracy_score(y_test, y_pred_knn), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_knn).tolist(),
        "k_values": list(range(1, 21)),
        "k_accuracies": accuracy_scores,
    }
}

# حفظ النتايج
with open("saved_models/results.json", "w") as f:
    json.dump(results, f)

print("Results saved!")
print("All models and preprocessors saved successfully in 'saved_models' folder!")
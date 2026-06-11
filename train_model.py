# %%
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# %%
df = pd.read_csv("ILPD.csv")

# %%
df = df.drop_duplicates().reset_index(drop=True)


# %%
if "Gender" in df.columns:
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"].astype(str))

# %%
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# %%
print("Shape after cleaning:", df.shape)
df.head()

# %%
def add_medical_ratios(df):
    df = df.copy()
    # Bilirubin ratio
    df["DB_TB_Ratio"] = df["direct_bilirubin"] / (df["tot_bilirubin"] + 1e-8)
    # Enzyme ratios
    df["AST_ALT_Ratio"] = df["sgot"] / (df["sgpt"] + 1e-8)
    df["ALP_ALT_Ratio"] = df["alkphos"] / (df["sgpt"] + 1e-8)
    # Protein ratios
    df["Albumin_TP_Ratio"] = df["albumin"] / (df["tot_proteins"] + 1e-8)
    # Age × enzyme index
    df["Age_Enzyme_Index"] = df["age"] * (df["sgot"] + df["sgpt"] + df["alkphos"])
    return df

df = add_medical_ratios(df)
df.head()


# %%
def assign_severity(df):
    severity = []
    for _, r in df.iterrows():
        tb = r["tot_bilirubin"]
        alb = r["albumin"]
        ast_alt = r["AST_ALT_Ratio"]
        alt = r["sgpt"]
        ast = r["sgot"]
        
        # Severe: strong markers
        if tb > 3.0 or alb < 3.0 or (ast > 200 and alt > 200):
            severity.append(2)  # Severe
        # Moderate
        elif tb > 1.5 or alb < 3.5 or ast_alt > 2 or (ast > 100 or alt > 100):
            severity.append(1)  # Moderate
        else:
            severity.append(0)  # Mild
    df["Severity"] = severity
    return df

df = assign_severity(df)
df["Severity"].value_counts()


# %%
# ---------------- Phase 4: Train/Test Split + Scaling + SMOTEENN ----------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.combine import SMOTEENN

# Features (exclude target Severity)
X = df.drop(columns=["Severity"], errors="ignore")

# Keep only numeric columns
X = X.select_dtypes(include=[float, int])

# Target
y = df["Severity"]

# Train/test split (stratified to preserve class proportions)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Scaling numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Balance the training set using SMOTEENN
smoteenn = SMOTEENN(random_state=42)
X_train_res, y_train_res = smoteenn.fit_resample(X_train_scaled, y_train)

# Display class distribution after balancing
print("Class distribution after SMOTEENN:")
print(pd.Series(y_train_res).value_counts())

# Output shapes
print(f"Original X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"Resampled X_train shape: {X_train_res.shape}, y_train shape: {y_train_res.shape}")
print(f"X_test shape: {X_test_scaled.shape}, y_test shape: {y_test.shape}")


# %%
# ---------------- Phase 0: Imports ----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline

# ---------------- Phase 1: Filter Classes ----------------
df = df[df['Severity'].isin([0,1,2])]  # keep only 3 classes
X = df.drop(columns=['Severity'], errors='ignore')
X = X.select_dtypes(include=[float, int])
y = df['Severity'].values.ravel()  # flatten to 1D

# ---------------- Phase 2: Train/Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

y_train = np.ravel(y_train)
y_test = np.ravel(y_test)

# ---------------- Phase 3: Base Models ----------------
base_models = {
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=300, random_state=42)
}

meta_learners = {
    'LogisticRegression': LogisticRegression(max_iter=300),
    'CatBoost': CatBoostClassifier(iterations=300, learning_rate=0.05, verbose=False, random_state=42)
}

# ---------------- Phase 4: Helper Functions ----------------
def evaluate_model(model, X_test, y_test, name):
    """Evaluate a model and return metrics dictionary"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'F1 Macro': f1_score(y_test, y_pred, average='macro'),
        'Confusion Matrix': confusion_matrix(y_test, y_pred),
        'Classification Report': classification_report(y_test, y_pred)
    }
    
    # ROC data for multi-class
    if y_prob is not None:
        y_test_bin = label_binarize(y_test, classes=[0,1,2])
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(y_test_bin.shape[1]):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        metrics['ROC'] = (fpr, tpr, roc_auc)
    
    return metrics

def plot_confusion_matrix(cm, classes, title):
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

def plot_roc(fpr, tpr, roc_auc, title):
    plt.figure(figsize=(6,5))
    for i, color in zip(range(len(roc_auc)), ['blue','green','red']):
        plt.plot(fpr[i], tpr[i], color=color, label=f'Class {i} (AUC = {roc_auc[i]:.2f})')
    plt.plot([0,1],[0,1],'k--')
    plt.title(title)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.show()

# ---------------- Phase 5: Train & Evaluate Base Models ----------------
results_base = {}
for name, model in base_models.items():
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('smoteenn', SMOTEENN(random_state=42)),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test, name)
    results_base[name] = metrics
    
    print(f"\n{name} Metrics:")
    print(f"Accuracy: {metrics['Accuracy']:.4f}, Balanced Accuracy: {metrics['Balanced Accuracy']:.4f}, F1 Macro: {metrics['F1 Macro']:.4f}")
    print(metrics['Classification Report'])
    plot_confusion_matrix(metrics['Confusion Matrix'], classes=[0,1,2], title=f"{name} Confusion Matrix")
    
    if 'ROC' in metrics:
        fpr, tpr, roc_auc = metrics['ROC']
        plot_roc(fpr, tpr, roc_auc, title=f"{name} ROC Curves")

# ---------------- Phase 6: Train & Evaluate Stacking Ensembles ----------------
results_meta = {}
for meta_name, meta_model in meta_learners.items():
    stacking_model = StackingClassifier(
        estimators=[(n, m) for n, m in base_models.items()],
        final_estimator=meta_model,
        cv=5,
        n_jobs=-1
    )
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('smoteenn', SMOTEENN(random_state=42)),
        ('stack', stacking_model)
    ])
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test, meta_name)
    results_meta[meta_name] = metrics
    
    print(f"\nStacking Ensemble with {meta_name} Metrics:")
    print(f"Accuracy: {metrics['Accuracy']:.4f}, Balanced Accuracy: {metrics['Balanced Accuracy']:.4f}, F1 Macro: {metrics['F1 Macro']:.4f}")
    print(metrics['Classification Report'])
    plot_confusion_matrix(metrics['Confusion Matrix'], classes=[0,1,2], title=f"Stacking with {meta_name} Confusion Matrix")
    
    if 'ROC' in metrics:
        fpr, tpr, roc_auc = metrics['ROC']
        plot_roc(fpr, tpr, roc_auc, title=f"Stacking with {meta_name} ROC Curves")

# ---------------- Phase 7: Summary Bar Chart ----------------
import matplotlib.pyplot as plt

all_models = list(results_base.keys()) + [f"Stacking-{k}" for k in results_meta.keys()]
f1_scores = [results_base[m]['F1 Macro'] for m in results_base] + [results_meta[m]['F1 Macro'] for m in results_meta]

plt.figure(figsize=(8,5))
plt.barh(all_models, f1_scores, color='skyblue')
plt.xlabel('F1 Macro Score')
plt.title('F1 Macro Comparison of Base and Stacking Models')
plt.xlim(0,1)
plt.show()


# %%
# ---------------- Phase 8: Select Best Meta-Learner ----------------
best_meta = max(results_meta, key=lambda k: results_meta[k]['F1 Macro'])
print(f"\n*** Selected Best Meta-Learner for Stacking: {best_meta} ***")

# Bar chart of F1 Macro for all models, highlighting best meta-learner
all_models = list(results_base.keys()) + [f"Stacking-{k}" for k in results_meta.keys()]
f1_scores = [results_base[m]['F1 Macro'] for m in results_base] + [results_meta[m]['F1 Macro'] for m in results_meta]

colors = []
for m in all_models:
    if m == f"Stacking-{best_meta}":
        colors.append('orange')  # highlight best meta-learner
    else:
        colors.append('skyblue')

plt.figure(figsize=(8,5))
plt.barh(all_models, f1_scores, color=colors)
plt.xlabel('F1 Macro Score')
plt.title('F1 Macro Comparison of Base and Stacking Models (Best Meta-Learner Highlighted)')
plt.xlim(0,1)
plt.show()


# %%
# ---------------- Train vs Test Metrics for Base Models ----------------
train_test_comparison = {}

# Base Models
for name, model in base_models.items():
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('smoteenn', SMOTEENN(random_state=42)),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)
    
    # Evaluate on training set
    train_metrics = evaluate_model(pipeline, X_train, y_train, f"{name} - Train")
    # Test metrics are already in results_base
    test_metrics = results_base[name]
    
    train_test_comparison[name] = {'train': train_metrics, 'test': test_metrics}

# ---------------- Train vs Test Metrics for Stacking Ensembles ----------------
for meta_name, meta_model in meta_learners.items():
    stacking_model = StackingClassifier(
        estimators=[(n, m) for n, m in base_models.items()],
        final_estimator=meta_model,
        cv=5,
        n_jobs=-1
    )
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('smoteenn', SMOTEENN(random_state=42)),
        ('stack', stacking_model)
    ])
    pipeline.fit(X_train, y_train)
    
    # Evaluate on training set
    train_metrics = evaluate_model(pipeline, X_train, y_train, f"Stacking-{meta_name} - Train")
    # Test metrics are already in results_meta
    test_metrics = results_meta[meta_name]
    
    train_test_comparison[f"Stacking-{meta_name}"] = {'train': train_metrics, 'test': test_metrics}

# ---------------- Print Comparison ----------------
for model_name, metrics in train_test_comparison.items():
    print(f"\n--- {model_name} ---")
    print(f"Training F1 Macro: {metrics['train']['F1 Macro']:.4f}, Test F1 Macro: {metrics['test']['F1 Macro']:.4f}")
    print(f"Training Accuracy: {metrics['train']['Accuracy']:.4f}, Test Accuracy: {metrics['test']['Accuracy']:.4f}")
    print(f"Training Balanced Accuracy: {metrics['train']['Balanced Accuracy']:.4f}, Test Balanced Accuracy: {metrics['test']['Balanced Accuracy']:.4f}")


# %%
# Evaluate on training set
train_metrics = evaluate_model(pipeline, X_train, y_train, "Training Set")
print("Training Metrics for Best Stacking Ensemble:")
print(f"Accuracy: {train_metrics['Accuracy']:.4f}")
print(f"Balanced Accuracy: {train_metrics['Balanced Accuracy']:.4f}")
print(f"F1 Macro: {train_metrics['F1 Macro']:.4f}")

# Evaluate on test set
test_metrics = evaluate_model(pipeline, X_test, y_test, "Test Set")
print("\nTest Metrics for Best Stacking Ensemble:")
print(f"Accuracy: {test_metrics['Accuracy']:.4f}")
print(f"Balanced Accuracy: {test_metrics['Balanced Accuracy']:.4f}")
print(f"F1 Macro: {test_metrics['F1 Macro']:.4f}")


# %%
import numpy as np
import matplotlib.pyplot as plt



def plot_train_test_curve(model, X_train, y_train, X_test, y_test, name, steps=5):
    train_sizes = np.linspace(0.1, 1.0, steps)
    train_scores, test_scores = [], []
    
    n_samples = X_train.shape[0]
    
    for frac in train_sizes:
        end = max(1, int(frac * n_samples))
        X_frac, y_frac = X_train[:end], y_train[:end]
        
        model.fit(X_frac, y_frac)
        y_train_pred = model.predict(X_frac)
        y_test_pred = model.predict(X_test)
        
        train_scores.append(f1_score(y_frac, y_train_pred, average='macro'))
        test_scores.append(f1_score(y_test, y_test_pred, average='macro'))
    
    plt.plot(train_sizes, train_scores, 'o--', label=f'{name} Train')
    plt.plot(train_sizes, test_scores, 'o-', label=f'{name} Test')
    plt.title(f'Train vs Test Learning Curve ({name})')
    plt.xlabel('Fraction of Training Data')
    plt.ylabel('F1 Macro Score')
    plt.ylim(0,1)
    plt.grid(True)
    plt.legend()
    plt.show()


# ---------------- Base Models ----------------
for name, model in base_models.items():
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('smoteenn', SMOTEENN(random_state=42)),
        ('model', model)
    ])
    plot_train_test_curve(pipeline, X_train, y_train, X_test, y_test, name)

# ---------------- Stacking Ensemble (Best Meta Learner) ----------------
best_meta = 'CatBoost'  # as per your previous results
stacking_model = StackingClassifier(
    estimators=[(n, m) for n, m in base_models.items()],
    final_estimator=meta_learners[best_meta],
    n_jobs=-1
)
pipeline_stack = Pipeline([
    ('scaler', StandardScaler()),
    ('smoteenn', SMOTEENN(random_state=42)),
    ('stack', stacking_model)
])
plot_train_test_curve(pipeline_stack, X_train, y_train, X_test, y_test, f'Stacking-{best_meta}')


# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

# Base models
base_models = [
    ('KNN', KNeighborsClassifier(n_neighbors=5)),
    ('SVM', SVC(kernel='rbf', probability=True, random_state=42)),
    ('RandomForest', RandomForestClassifier(n_estimators=300, random_state=42))
]

# Meta learner
meta_learner = LogisticRegression(max_iter=300)

# Create stacking classifier
stacking_model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5,
    n_jobs=-1
)

# Pipeline with scaling and SMOTEENN
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smoteenn', SMOTEENN(random_state=42)),
    ('stack', stacking_model)
])

# Manually compute train/test performance for increasing training sizes
train_sizes = np.linspace(0.1, 1.0, 5)
train_acc, test_acc = [], []
train_f1, test_f1 = [], []

for frac in train_sizes:
    n_samples = int(frac * X_train.shape[0])
    X_subset, y_subset = X_train[:n_samples], y_train[:n_samples]
    
    # Fit model
    pipeline.fit(X_subset, y_subset)
    
    # Predict train and test
    y_train_pred = pipeline.predict(X_subset)
    y_test_pred = pipeline.predict(X_test)
    
    # Record metrics
    train_acc.append(accuracy_score(y_subset, y_train_pred))
    test_acc.append(accuracy_score(y_test, y_test_pred))
 

# Plot learning curves
plt.figure(figsize=(8,5))
plt.plot(train_sizes, train_acc, 'o-', label='Train Accuracy')
plt.plot(train_sizes, test_acc, 'o-', label='Test Accuracy')

plt.xlabel('Fraction of Training Data')
plt.ylabel('Score')
plt.title('Train/Test Learning Curve - Stacking (LogisticRegression)')
plt.legend()
plt.grid(True)
plt.show()


# %%
import shap
import numpy as np
import matplotlib.pyplot as plt
import os

# =====================================================
# 1. Extract model from pipeline
# =====================================================
if hasattr(pipeline, "named_steps") and "clf" in pipeline.named_steps:
    model = pipeline.named_steps["clf"]
else:
    model = pipeline

print("Using model:", type(model))

# =====================================================
# 2. Compute SHAP values
# =====================================================
is_tree = (
    "RandomForest" in type(model).__name__
    or "CatBoost" in type(model).__name__
    or "XGB" in type(model).__name__
    or "LGBM" in type(model).__name__
)

X_explain = X_test.copy()
feature_names = X_explain.columns.tolist()

if is_tree:
    # TreeExplainer for RF / CatBoost / XGB / LGB
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_explain)

else:
    # KernelExplainer for non-tree models
    background = shap.sample(X_train, 100)
    explainer = shap.KernelExplainer(lambda z: model.predict_proba(z), background)
    shap_values = explainer.shap_values(X_explain, nsamples=200)

# =====================================================
# 3. Standardize SHAP output format
#    Final expected shape: (samples, features, classes)
# =====================================================
print("Raw SHAP shape returned:", np.array(shap_values).shape)

# If output is list[class] → convert to (samples, features, classes)
if isinstance(shap_values, list):
    shap_values = np.array(shap_values)               # (classes, samples, features)
    shap_values = np.transpose(shap_values, (1, 2, 0))  # → (samples, features, classes)

print("Final SHAP shape:", shap_values.shape)

n_samples, n_features, n_classes = shap_values.shape

# =====================================================
# 4. Create output folder
# =====================================================
out_dir = "shap_outputs"
os.makedirs(out_dir, exist_ok=True)

# =====================================================
# 5. Per-class SHAP summary plots
# =====================================================
for cls in range(n_classes):
    plt.figure(figsize=(8,6))
    shap.summary_plot(
        shap_values[:, :, cls],        # (samples, features)
        X_explain,
        feature_names=feature_names,
        show=False
    )
    plt.title(f"SHAP Summary Plot – Class {cls}")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/shap_summary_class_{cls}.png", dpi=150)
    plt.close()
    print(f"Saved shap_summary_class_{cls}.png")

# =====================================================
# 6. One global SHAP summary (mean abs SHAP)
# =====================================================
mean_abs = np.mean(np.abs(shap_values), axis=(0, 2))  # mean across samples & classes
order = np.argsort(mean_abs)[::-1]

plt.figure(figsize=(8,6))
plt.barh([feature_names[i] for i in order], mean_abs[order])
plt.gca().invert_yaxis()
plt.xlabel("Mean |SHAP Value| Across Classes")
plt.title("Global Feature Importance")
plt.tight_layout()
plt.savefig(f"{out_dir}/shap_global_mean_abs.png", dpi=150)
plt.close()

print("Saved shap_global_mean_abs.png")


# %%
import os
os.getcwd()


# %%
import os
print("Current working directory:", os.getcwd())
print("SHAP folder should be at:", os.path.join(os.getcwd(), "shap_outputs"))


# %%
# CLASS-WISE MEAN ABSOLUTE SHAP BAR PLOTS
import numpy as np
import matplotlib.pyplot as plt

for cls in range(n_classes):

    # Compute mean |SHAP| per feature for that class
    mean_abs_class = np.mean(np.abs(shap_values[:, :, cls]), axis=0)

    # Sort by importance
    order = np.argsort(mean_abs_class)[::-1]
    sorted_features = [feature_names[i] for i in order]
    sorted_values = mean_abs_class[order]

    # Plot
    plt.figure(figsize=(8,6))
    plt.barh(sorted_features, sorted_values)
    plt.gca().invert_yaxis()

    plt.title(f"Mean |SHAP| Feature Importance for Class {cls}")
    plt.xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
    plt.tight_layout()

    plt.show()       # show in notebook


# %%
df['Severity'].unique()


# %%
# Extract classifier
if hasattr(pipeline, "named_steps") and "clf" in pipeline.named_steps:
    clf = pipeline.named_steps["clf"]
else:
    clf = pipeline

# Get classes
class_names = clf.classes_
print("Class labels:", class_names)


# %%
import joblib

# Suppose 'model' is your trained model
joblib.dump(model, "model.joblib")



# %%
joblib.dump(scaler, "scaler.joblib")



# %%
import os

# Current working directory
print(os.getcwd())


# %%




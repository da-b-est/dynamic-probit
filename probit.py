
import pandas as pd
import pandas_datareader.data as web
import datetime
import requests
from bs4 import BeautifulSoup
import zipfile
import numpy as np
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import statsmodels.api as sm
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.discrete.discrete_model import Probit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix



#1. Collect the data

# Define the time range
start = datetime.datetime(1990, 1, 1)
end = datetime.datetime.today()

# Define FRED series codes for required macroeconomic indicators
fred_series = {
    "CPI": "CPIAUCNS",        # Consumer Price Index (CPI)
    "Default_Spread": "BAA10Y", # Moody's BAA - 10-year Treasury Spread
    "Market_Dividend_Yield": "DGS10", # 10-year Treasury Yield (as a proxy)
    "Market_Volatility": "VIXCLS",    # CBOE Volatility Index (VIX)
    "Excess_Returns": "SP500"  # S&P 500 as a proxy for excess returns
}

# Fetch data from FRED
fred_data = {}
for name, series in fred_series.items():
    try:
        fred_data[name] = web.DataReader(series, 'fred', start, end)
    except Exception as e:
        print(f"Failed to fetch {name}: {e}")

# Convert to DataFrame
fred_df = pd.concat(fred_data.values(), axis=1)
fred_df.columns = fred_data.keys()

# Save to CSV
fred_df.to_csv("fred_macroeconomic_data.csv")
print("FRED Data Saved Successfully!")



# Define Ken French's data URL (Industry Portfolios 10 value-weighted)
ken_french_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"

# Download the file
response = requests.get(ken_french_url)
zip_file_path = "ken_french_data.zip"

# Save the file
with open(zip_file_path, "wb") as f:
    f.write(response.content)

print("Ken French's industry portfolio data downloaded!")

# Extract the downloaded file
with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall("ken_french_data")

print("Ken French data extracted successfully!")

# Load the industry portfolio CSV (Update filename based on extracted files)
industry_data = pd.read_csv("ken_french_data/10_Industry_Portfolios_daily.CSV", skiprows=10, index_col=0)

# Convert index to datetime
industry_data.index = pd.to_datetime(industry_data.index, errors='coerce')

# Save as CSV
industry_data.to_csv("ken_french_industry_returns.csv")
print("Industry return data processed and saved!")


#2. Pre-process the data

# Load the data
fred_df = pd.read_csv("fred_macroeconomic_data.csv", index_col=0, parse_dates=True)
industry_df = pd.read_csv("ken_french_industry_returns.csv", index_col=0, parse_dates=True)

# Interpolate missing values using forward filling for specific columns
variables_to_interpolate = [
    "CPI",
    "Default_Spread",
    "Market_Dividend_Yield",
    "Market_Volatility",
    "Excess_Returns"
]
fred_df[variables_to_interpolate] = fred_df[variables_to_interpolate].fillna(method='ffill')

print("Data Loaded Successfully!")


# Drop all rows with dates before 2015-03-02
fred_df = fred_df[fred_df.index >= "2015-03-02"]
industry_df = industry_df[industry_df.index >= "2015-03-02"]

print("Data Loaded and Processed Successfully!")


#Transform to logarithmic form or inverse hyperbolic sin transform
def log_transform(series):
    return np.log1p(series)

def ihs_transform(series):
    return np.arcsinh(series)

# Apply transformation where applicable
transformed_cols = ["CPI", "Default_Spread", "Market_Dividend_Yield", "Market_Volatility", "Excess_Returns"]
for col in transformed_cols:
    if (fred_df[col] > 0).all():  # If all values are positive, apply log transform
        fred_df[col] = log_transform(fred_df[col])
    else:
        fred_df[col] = ihs_transform(fred_df[col])  # Apply inverse hyperbolic sine transform

print("Log/Inverse Hyperbolic Sine Transformation Applied!")



#Check Stationarity
def check_stationarity(series):
    if series.nunique() == 1:  # Check if the column has only one unique value
        print(f"Skipping {series.name}: Constant Value Detected")
        return
    
    result = adfuller(series.dropna(), autolag='AIC')  # Use AIC for best lag selection
    print(f"ADF Test for {series.name}: p-value = {result[1]:.5f} {'(Stationary)' if result[1] < 0.05 else '(Non-Stationary)'}")

# Apply ADF test to all columns
for col in fred_df.columns:
    check_stationarity(fred_df[col])


#Apply differencing for non-stationary variables

#Differencing for Daily Variables
daily_variables = ['Default_Spread', 'Market_Dividend_Yield', 'Excess_Returns']
for var in daily_variables:
    fred_df[f'{var}_diff'] = fred_df[var].diff()
    fred_df.drop(columns=[var], inplace=True)

# Check stationarity again for all transformed variables
for col in fred_df.columns:
    check_stationarity(fred_df[col])


#Handling CPI differencing which is a yearly data
# --- Extract CPI into a separate DataFrame ---
cpi_df = fred_df[['CPI']].copy()

# --- Keep only the first occurrence of each unique CPI value ---
cpi_unique = cpi_df[cpi_df['CPI'].ne(cpi_df['CPI'].shift())]

# --- Check stationarity of raw CPI ---
def check_stationarity(series, name="Series"):
    if series.nunique() == 1:
        print(f"Skipping {name}: Constant Value Detected")
        return
    
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"ADF Test for {name}: p-value = {result[1]:.5f} {'(Stationary)' if result[1] < 0.05 else '(Non-Stationary)'}")

check_stationarity(cpi_unique['CPI'], name="CPI (Before Differencing)")

# --- Try First-Order Differencing ---
cpi_unique['CPI_diff'] = cpi_unique['CPI'].diff()
check_stationarity(cpi_unique['CPI_diff'], name="CPI (First-Order Differencing)")

# --- If still non-stationary, try Second-Order Differencing ---
cpi_unique['CPI_diff2'] = cpi_unique['CPI_diff'].diff()
check_stationarity(cpi_unique['CPI_diff2'], name="CPI (Second-Order Differencing)")

# --- Try Log Differencing ---
cpi_unique['CPI_log'] = np.log(cpi_unique['CPI'])
cpi_unique['CPI_log_diff'] = cpi_unique['CPI_log'].diff()
check_stationarity(cpi_unique['CPI_log_diff'], name="CPI (Log Differencing)")

# --- Try Seasonal Differencing (12 periods, assuming annual cycle) ---
cpi_unique['CPI_seasonal_diff'] = cpi_unique['CPI'].diff(12)
check_stationarity(cpi_unique['CPI_seasonal_diff'], name="CPI (Seasonal Differencing)")

# --- Select the best transformation ---
if cpi_unique['CPI_diff2'].dropna().shape[0] > 0 and adfuller(cpi_unique['CPI_diff2'].dropna())[1] < 0.05:
    selected_col = 'CPI_diff2'
elif cpi_unique['CPI_log_diff'].dropna().shape[0] > 0 and adfuller(cpi_unique['CPI_log_diff'].dropna())[1] < 0.05:
    selected_col = 'CPI_log_diff'
elif cpi_unique['CPI_seasonal_diff'].dropna().shape[0] > 0 and adfuller(cpi_unique['CPI_seasonal_diff'].dropna())[1] < 0.05:
    selected_col = 'CPI_seasonal_diff'
elif cpi_unique['CPI_diff'].dropna().shape[0] > 0 and adfuller(cpi_unique['CPI_diff'].dropna())[1] < 0.05:
    selected_col = 'CPI_diff'
else:
    raise ValueError("CPI is still non-stationary after all transformations. Consider other methods.")

print(f"Selected Transformation for CPI: {selected_col}")

# --- Merge back into fred_df ---
fred_df.drop(columns=['CPI'], errors='ignore', inplace=True)
fred_df = fred_df.merge(cpi_unique[[selected_col]], left_index=True, right_index=True, how='left')

# --- Forward-fill missing values ---
fred_df[selected_col] = fred_df[selected_col].fillna(method='ffill')

print(f"CPI ({selected_col}) Differenced and Reintegrated into fred_df Successfully!")


# Drop all rows with dates before 2015-05-01 since there are no values in CPI for these dates
fred_df = fred_df[fred_df.index >= "2015-05-01"]
industry_df = industry_df[industry_df.index >= "2015-05-01"]

#Now all of them are stationary.


# Rename transformed columns back to original names
rename_dict = {
    'Default_Spread_diff': 'Default_Spread',
    'Market_Dividend_Yield_diff': 'Market_Dividend_Yield',
    'Excess_Returns_diff': 'Excess_Returns',
    'CPI_diff2': 'CPI'  # Assuming CPI_diff2 was selected as stationary
}

# Apply renaming
fred_df.rename(columns=rename_dict, inplace=True)

print("Column names successfully updated:")
print(fred_df.columns)



#Create binary dependent variables
# Convert excess returns into binary (1 if return >= 0, 0 otherwise)
fred_df['Excess_Returns_Binary'] = (fred_df['Excess_Returns'] >= 0).astype(int)

# Drop original Excess_Returns column
fred_df.drop(columns=['Excess_Returns'], inplace=True)

print("Excess Returns Converted to Binary Format!")


# Function to create lagged features
def create_lags(df, lag=1):
    df_lagged = df.copy()
    for col in df.columns:
        df_lagged[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df_lagged

# Create 1-month lagged variables
fred_lagged = create_lags(fred_df, lag=1)

# Drop rows with NaN after lagging
fred_lagged.dropna(inplace=True)

print("Lagged Variables Created Successfully!")


# Save the cleaned data
fred_lagged.to_csv("fred_lagged.csv")
print("Final Preprocessed Data Saved!")



#3. Estimate a Static probit Model

# Load the preprocessed dataset
fred_lagged = pd.read_csv("fred_lagged.csv", index_col=0, parse_dates=True)

# Define the dependent variable (binary excess returns)
y = fred_lagged['Excess_Returns_Binary']

# Define the independent variables (predictors)
X = fred_lagged.drop(columns=['Excess_Returns_Binary'])  # Exclude target variable

# Add a constant term for the Probit model
X = sm.add_constant(X)

print("Data Loaded for Probit Model!")


# Estimate Probit model
probit_model = sm.Probit(y, X)
probit_results = probit_model.fit()


# Print summary
print(probit_results.summary())


# Convert summary to LaTeX format
latex_summary = probit_results.summary().as_latex()

# Save to a .tex file
with open("probit_model_results.tex", "w") as f:
    f.write(latex_summary)

print("Probit Model Results Saved in LaTeX Format as probit_model_results.tex!")



#Diagnostics

#Check for Missing Values
print(fred_lagged.isnull().sum())  # Count NaNs in each column
print(fred_lagged.describe())  # Check min/max values
#No missing values

#Check for Constant or Near-Constant Columns
print(fred_lagged.nunique())  # Count unique values per column
#No constant or near-constant columns

# Compute correlation matrix
corr_matrix = fred_lagged.corr()

# Convert to LaTeX format
latex_corr = corr_matrix.to_latex(float_format="%.4f")

# Print LaTeX code
print(latex_corr)



# Select specified variables from fred_lagged
variables = [
    'Market_Volatility', 'Default_Spread', 'Market_Dividend_Yield', 'CPI',
    'Excess_Returns_Binary', 'Market_Volatility_lag1',
    'Default_Spread_lag1', 'Market_Dividend_Yield_lag1', 'CPI_lag1',
    'Excess_Returns_Binary_lag1'
]

# Compute correlation matrix
corr_matrix = fred_lagged[variables].corr()

# Create heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, square=True)

# Add title
plt.title("Correlation Matrix Heatmap", fontsize=14)

# Show the plot
plt.show()



# Optionally, save to a file
with open("correlation_matrix.tex", "w") as f:
    f.write(latex_corr)
    
#Check multicollinearity
X = sm.add_constant(fred_lagged.drop(columns=['Excess_Returns_Binary']))
vif = pd.DataFrame()
vif["Variable"] = X.columns
vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif)


#Check Balance of Dependent Variable
print(y.value_counts(normalize=True))  # Show proportion of 0s and 1s



# Marginal Effects
marginal_effects = probit_results.get_margeff()
print(marginal_effects.summary())
latex_marginal = marginal_effects.summary().as_latex()

# Save marginal effects to LaTeX file
with open("probit_marginal_effects.tex", "w") as f:
    f.write(latex_marginal)

print("Marginal Effects Saved in LaTeX Format as probit_marginal_effects.tex!")



# Predict probabilities
y_pred_prob = probit_results.predict(X)

# Convert probabilities to binary predictions (Threshold = 0.5)
y_pred = (y_pred_prob >= 0.5).astype(int)

# Compute Accuracy
accuracy = accuracy_score(y, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# Confusion Matrix
conf_matrix = confusion_matrix(y, y_pred)
print("Confusion Matrix:\n", conf_matrix)

# AUC-ROC Score
auc_roc = roc_auc_score(y, y_pred_prob)
print(f"AUC-ROC Score: {auc_roc:.4f}")



#4. Extend to dynamic models

# Load the dataset
fred_lagged = pd.read_csv("fred_lagged.csv", index_col=0, parse_dates=True)

# Define the dependent variable (binary excess returns)
y = fred_lagged['Excess_Returns_Binary']

# Define independent variables
X = fred_lagged.drop(columns=['Excess_Returns_Binary'])



# Add a constant term
X = sm.add_constant(X)

# Drop one of the highly correlated predictors
X = X.drop(columns=['CPI_lag1'])  # Drop the lagged CPI since it has high VIF
X = X.drop(columns=['Market_Dividend_Yield_lag1'])  # Drop lagged MDY


# Create lagged dependent variable for Dynamic Probit Model
y_lag1 = y.shift(1)  # Y_{t-1}
X['Excess_Returns_Binary_lag1'] = y_lag1

# Drop NaN rows (caused by lagging)
X = X.dropna()
y = y.loc[X.index]

print("Data Loaded and Prepared for Dynamic Models!")



# Fit Dynamic Probit Model
probit_dynamic = Probit(y, X)
probit_dynamic_results = probit_dynamic.fit()

# Print summary
print(probit_dynamic_results.summary())



# Compute Predicted Probability (Pi_t-1) from Static Probit Model
X_ar = X.copy()
X_ar['pi_lag1'] = pd.Series(probit_dynamic_results.predict(), index=X_ar.index).shift(1)

# Drop NaN rows
X_ar = X_ar.dropna()
y = y.loc[X_ar.index]

# Fit Autoregressive Probit Model
probit_ar = Probit(y, X_ar)
probit_ar_results = probit_ar.fit()

# Print summary
print(probit_ar_results.summary())



# Create Dataset for Combined Model
X_combined = X.copy()
X_combined['pi_lag1'] = pd.Series(probit_dynamic_results.predict(), index=X_combined.index).shift(1)  # Fix applied
X_combined['Excess_Returns_Binary_lag1'] = y.shift(1)  # Lagged dependent variable

# Drop NaN rows
X_combined = X_combined.dropna()
y = y.loc[X_combined.index]  # Align y with new dataset

# Fit Combined Probit Model
probit_combined = sm.Probit(y, X_combined)
probit_combined_results = probit_combined.fit()

# Print summary
print(probit_combined_results.summary())


# Save model summaries as LaTeX
models = {
    "dynamic_probit.tex": probit_dynamic_results,
    "autoregressive_probit.tex": probit_ar_results,
    "combined_probit.tex": probit_combined_results,
}

for filename, model in models.items():
    with open(filename, "w") as f:
        f.write(model.summary().as_latex())

print("All model results saved in LaTeX format!")



#Compare Model Performance
print(f"Dynamic Probit AIC: {probit_dynamic_results.aic}, BIC: {probit_dynamic_results.bic}")
print(f"Autoregressive Probit AIC: {probit_ar_results.aic}, BIC: {probit_ar_results.bic}")
print(f"Combined Probit AIC: {probit_combined_results.aic}, BIC: {probit_combined_results.bic}")



#Evaluate Model Predictions (Accuracy, AUC-ROC, Confusion Matrix)

# Function to ensure index consistency
def ensure_index_match(X, y):
    common_index = X.index.intersection(y.index)  # Find common timestamps
    X_aligned = X.loc[common_index]
    y_aligned = y.loc[common_index]
    return X_aligned, y_aligned

# Evaluate Model Function
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

def evaluate_model(model_results, X, y):
    # Ensure proper index matching
    X, y = ensure_index_match(X, y)
    
    # Get predictions
    y_pred_prob = pd.Series(model_results.predict(X), index=X.index)
    y_pred = (y_pred_prob >= 0.5).astype(int)  # Convert to binary
    
    # Compute Metrics
    accuracy = accuracy_score(y, y_pred)
    auc_roc = roc_auc_score(y, y_pred_prob)
    conf_matrix = confusion_matrix(y, y_pred)
    
    # Print Results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC-ROC Score: {auc_roc:.4f}")
    print("Confusion Matrix:\n", conf_matrix)

# Evaluate each model ensuring correct index alignment
print("Dynamic Probit Model:")
evaluate_model(probit_dynamic_results, X, y)

print("\nAutoregressive Probit Model:")
evaluate_model(probit_ar_results, X_ar, y)

print("\nCombined Probit Model:")
evaluate_model(probit_combined_results, X_combined, y)


#5. Use Machine Learning Models

# Load dataset
fred_lagged = pd.read_csv("fred_lagged.csv", index_col=0, parse_dates=True)

# Define dependent (Y) and independent variables (X)
y = fred_lagged['Excess_Returns_Binary']
X = fred_lagged.drop(columns=['Excess_Returns_Binary'])

# Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")


# Train Logistic Regression Model
logistic_model = LogisticRegression(solver='liblinear')
logistic_model.fit(X_train, y_train)

# Predictions
y_pred_logistic = logistic_model.predict(X_test)
y_prob_logistic = logistic_model.predict_proba(X_test)[:, 1]  # Probabilities

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred_logistic)
auc_roc = roc_auc_score(y_test, y_prob_logistic)

print(f"Logistic Regression - Accuracy: {accuracy:.4f}, AUC-ROC: {auc_roc:.4f}")


#Implement Support Vector Machines (SVM)
# Define parameter grid for tuning
svm_param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
svm_model = GridSearchCV(SVC(probability=True), svm_param_grid, cv=5, scoring='roc_auc')
svm_model.fit(X_train, y_train)

# Best model predictions
y_pred_svm = svm_model.best_estimator_.predict(X_test)
y_prob_svm = svm_model.best_estimator_.predict_proba(X_test)[:, 1]

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred_svm)
auc_roc = roc_auc_score(y_test, y_prob_svm)

print(f"SVM - Best Params: {svm_model.best_params_}, Accuracy: {accuracy:.4f}, AUC-ROC: {auc_roc:.4f}")



# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

accuracy_rf = accuracy_score(y_test, y_pred_rf)
auc_roc_rf = roc_auc_score(y_test, y_prob_rf)

print(f"Random Forest - Accuracy: {accuracy_rf:.4f}, AUC-ROC: {auc_roc_rf:.4f}")



# Gradient Boosting (XGBoost)
xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
auc_roc_xgb = roc_auc_score(y_test, y_prob_xgb)

print(f"XGBoost - Accuracy: {accuracy_xgb:.4f}, AUC-ROC: {auc_roc_xgb:.4f}")


# Build Neural Network Model
nn_model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile Model
nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train Model
nn_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1, validation_data=(X_test, y_test))

# Predictions
y_prob_nn = nn_model.predict(X_test).flatten()
y_pred_nn = (y_prob_nn >= 0.5).astype(int)

# Evaluate Model
accuracy_nn = accuracy_score(y_test, y_pred_nn)
auc_roc_nn = roc_auc_score(y_test, y_prob_nn)

print(f"Neural Network - Accuracy: {accuracy_nn:.4f}, AUC-ROC: {auc_roc_nn:.4f}")



# Store results

# Logistic Regression
accuracy_logistic = accuracy_score(y_test, y_pred_logistic)
auc_roc_logistic = roc_auc_score(y_test, y_prob_logistic)

# SVM
accuracy_svm = accuracy_score(y_test, y_pred_svm)
auc_roc_svm = roc_auc_score(y_test, y_prob_svm)

# Random Forest
accuracy_rf = accuracy_score(y_test, y_pred_rf)
auc_roc_rf = roc_auc_score(y_test, y_prob_rf)

# XGBoost
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
auc_roc_xgb = roc_auc_score(y_test, y_prob_xgb)

# Neural Network
accuracy_nn = accuracy_score(y_test, y_pred_nn)
auc_roc_nn = roc_auc_score(y_test, y_prob_nn)


results = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM", "Random Forest", "XGBoost", "Neural Network"],
    "Accuracy": [accuracy_score(y_test, y_pred_logistic), accuracy_score(y_test, y_pred_svm), 
                 accuracy_rf, accuracy_xgb, accuracy_nn],
    "AUC-ROC": [auc_roc_logistic, auc_roc_svm, auc_roc_rf, auc_roc_xgb, auc_roc_nn]
})

# Print comparison
print(results)

# Save results
results.to_csv("ml_model_comparison.csv", index=False)




#Create Visualizations

# Store model predictions and probabilities
model_results = {
    "Logistic Regression": (y_pred_logistic, y_prob_logistic),
    "SVM": (y_pred_svm, y_prob_svm),
    "Random Forest": (y_pred_rf, y_prob_rf),
    "XGBoost": (y_pred_xgb, y_prob_xgb),
    "Neural Network": (y_pred_nn, y_prob_nn)
}

# Define Colors for Plots
colors = ["blue", "green", "red", "purple", "orange"]


plt.figure(figsize=(10, 6))


# Plot ROC Curve for each model
for (model_name, (_, y_prob)), color in zip(model_results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2, label=f"{model_name} (AUC = {roc_auc:.2f})")


# Plot Random Classifier Line
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=2)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve for ML Models")
plt.legend(loc="lower right")
plt.show()

plt.figure(figsize=(10, 6))



# Plot Precision-Recall Curve for each model
for (model_name, (_, y_prob)), color in zip(model_results.items(), colors):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.plot(recall, precision, color=color, lw=2, label=f"{model_name}")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve for ML Models")
plt.legend(loc="upper right")
plt.show()

fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for (model_name, (y_pred, _)), ax, color in zip(model_results.items(), axes, colors):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
plt.show()


print(fred_lagged.columns)

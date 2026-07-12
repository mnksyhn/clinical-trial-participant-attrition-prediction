################################################################
# Clinical Trial Participant Attrition Prediction Platform
################################################################

# İş Problemi
#
# Klinik araştırmalarda katılımcı kaybı (participant attrition),
# çalışma süresinin uzamasına, maliyetlerin artmasına, istatistiksel
# gücün azalmasına ve çalışma başarısının olumsuz etkilenmesine neden
# olabilen önemli bir operasyonal problemdir.
#
# Klinik çalışmalar sırasında katılımcı kaybı riskinin erken tahmin edilmesi,
# riskli çalışmaların belirlenmesi, kaynak planlaması ve proaktif
# risk yönetimi açısından kritik öneme sahiptir.
#
#
# Veri Seti
# AstraZeneca Clinical Trial Attrition Dataset
#
# Kaynak:
# ClinicalTrials.gov + AACT (Aggregate Analysis of ClinicalTrials.gov)
#
#
# Orijinal Çalışma:
# AstraZeneca Clinical Trial Attrition Prediction Study
#
# Bu veri seti; tamamlanmış solunum hastalıkları klinik çalışmalarına ait
# toplulaştırılmış trial/cohort seviyesinde bilgileri içermektedir.
#
# Dataset repository:
#
# https://github.com/AstraZeneca/CTELC-Patient-Attrition-Model/blob/master/data/analysis_ready/Indexed_Analysis_Ready.csv
#
# Veri seti kapsamında:
#
# - Klinik çalışma özellikleri
# - Çalışma fazı bilgileri
# - Hastalık kategorileri
# - Hasta demografik özellikleri
# - Coğrafi faktörler
# - Advers olay (Adverse Event, AE) kaynaklı kayıp bilgileri
#
# kullanılmıştır.
#
#
# Bu proje kapsamında makine öğrenmesi yöntemleri kullanılarak:
#
# - Katılımcı kaybı (attrition) yüzdesi tahmini
# - AE bilgilerinin tahmin performansına etkisinin değerlendirilmesi
# - Katılımcı kaybında önemli özelliklerin belirlenmesi
# - Açıklanabilir yapay zeka (SHAP) ile model yorumlanması
#
# gerçekleştirilerek klinik araştırma operasyonlarında risk tahmini
# ve karar destek yaklaşımı geliştirilmesi amaçlanmaktadır.
################################################################

# 1. GEREKLILIKLER
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap


from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupKFold, train_test_split, cross_validate, RandomizedSearchCV
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)
# pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.float_format', lambda x: '%.3f' % x)


######################################
# Veri setine EDA işlemlerini uygulandı.
######################################

df = pd.read_csv("proje_2/Indexed_Analysis_Ready.csv", index_col=0)

######################################
# Genel Resim
######################################

def check_df(dataframe):
    print("##################### Shape #####################")
    print(dataframe.shape)
    print("##################### Types #####################")
    print(dataframe.dtypes)
    print("##################### Head #####################")
    print(dataframe.head())
    print("##################### Tail #####################")
    print(dataframe.tail())
    print("##################### NA #####################")
    print(dataframe.isnull().sum())
    print("##################### Quantiles #####################")
    numeric_df = dataframe.select_dtypes(include=["number"])
    print(numeric_df.quantile([0, 0.05, 0.50, 0.95, 0.99, 1]).T)

check_df(df)

######################################################
# Numerik Ve Kategorik Değişkenlerin Yakalanması
######################################################

def grab_col_names(dataframe, cat_th=10, car_th=20):
    """
    grab_col_names for given dataframe

    :param dataframe:
    :param cat_th:
    :param car_th:
    :return:
    """

    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes == "O"]

    num_but_cat = [col for col in dataframe.columns if dataframe[col].nunique() < cat_th and
                   dataframe[col].dtypes != "O"]

    cat_but_car = [col for col in dataframe.columns if dataframe[col].nunique() > car_th and
                   dataframe[col].dtypes == "O"]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes != "O"]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f'cat_cols: {len(cat_cols)}')
    print(f'num_cols: {len(num_cols)}')
    print(f'cat_but_car: {len(cat_but_car)}')
    print(f'num_but_cat: {len(num_but_cat)}')

    # cat_cols + num_cols + cat_but_car = değişken sayısı.
    # num_but_cat cat_cols'un içerisinde zaten.
    # dolayısıyla tüm şu 3 liste ile tüm değişkenler seçilmiş olacaktır: cat_cols + num_cols + cat_but_car
    # num_but_cat sadece raporlama için verilmiştir.

    return cat_cols, cat_but_car, num_cols

cat_cols, cat_but_car, num_cols = grab_col_names(df)

####################################################################
# Kategorik Değişken Analizi (Analysis of Categorical Variables)
####################################################################

def cat_summary(dataframe, col_name, plot=False):
    counts = dataframe[col_name].value_counts()
    ratios = 100 * dataframe[col_name].value_counts(normalize=True)

    print(pd.DataFrame({"Count": counts, "Ratio": ratios}))
    print("#" * 50)

    if plot:
        plt.figure(figsize=(10, 5))
        sns.barplot(
        x=counts.values,
        y=counts.index,
        orient='h',
        palette='Blues_r'
        )

        plt.ylabel(col_name)
        plt.title(f"{col_name}")
        sns.despine()
        plt.tight_layout()
        plt.show(block=True)

for col in cat_cols:
    cat_summary(df, col, plot=True)


####################################################################
# Sayısal Değişken Analizi (Analysis of Numerical Variables)
####################################################################

def num_summary(dataframe, numerical_col, plot=False):
    quantiles = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
    print(dataframe[numerical_col].describe(quantiles).T)

    if plot:
        plt.figure()
        dataframe[numerical_col].hist(bins=50)
        plt.xlabel(numerical_col)
        plt.title(numerical_col)
        plt.show(block=True)

    print("#####################################")

for col in num_cols:
    num_summary(df, col, True)

##########################################################
# Hedef Değişken Analizi (Analysis of Target Variable)
##########################################################

######################################################
# Kategorik Değişkenlerin Target Göre Analizi
######################################################

def target_summary_with_cat(dataframe, target, categorical_col):
    print(categorical_col)
    print(pd.DataFrame({"TARGET_MEAN": dataframe.groupby(categorical_col)[target].mean(),
                        "Count": dataframe[categorical_col].value_counts(),
                        "Ratio": 100 * dataframe[categorical_col].value_counts() / len(dataframe)}), end="\n\n\n")

for col in cat_cols:
    target_summary_with_cat(df, "dwp_all", col)

# Bağımlı değişkenin incelenmesi
df["dwp_all"].hist(bins=100)
plt.title("Dependent Variable: dwp_all")
plt.show(block=True)


############################################################################
# Korelasyon Analizi (Analysis of Correlation)
############################################################################

corr = df[num_cols].corr()

def high_correlated_cols(dataframe, plot=False, corr_th=0.70):
    corr = dataframe.corr()
    cor_matrix = corr.abs()
    upper_triangle_matrix = cor_matrix.where(np.triu(np.ones(cor_matrix.shape), k=1).astype(np.bool))
    drop_list = [col for col in upper_triangle_matrix.columns if any(upper_triangle_matrix[col] > corr_th)]
    if plot:
        import seaborn as sns
        import matplotlib.pyplot as plt
        sns.set(rc={'figure.figsize': (15, 15)})
        sns.heatmap(corr, cmap="RdBu")
        plt.show(block=True)
    return drop_list

high_correlated_cols(df[num_cols], plot=True)


######################################
# Feature Engineering
######################################

######################################
# Eksik Değer Analizi
######################################

def missing_values_table(dataframe, na_name=False):
    na_columns = [col for col in dataframe.columns if dataframe[col].isnull().sum() > 0]

    n_miss = dataframe[na_columns].isnull().sum().sort_values(ascending=False)

    ratio = (dataframe[na_columns].isnull().sum() / dataframe.shape[0] * 100).sort_values(ascending=False)

    missing_df = pd.concat([n_miss, np.round(ratio, 2)], axis=1, keys=['n_miss', 'ratio'])

    print(missing_df, end="\n")

    if na_name:
        return na_columns

missing_values_table(df)

#####################################
# Aykırı Değer Analizi
######################################

# Aykırı değerlerin baskılanması
def outlier_thresholds(dataframe, variable, low_quantile=0.10, up_quantile=0.90):
    quantile_one = dataframe[variable].quantile(low_quantile)
    quantile_three = dataframe[variable].quantile(up_quantile)
    interquantile_range = quantile_three - quantile_one
    up_limit = quantile_three + 1.5 * interquantile_range
    low_limit = quantile_one - 1.5 * interquantile_range
    return low_limit, up_limit


# Aykırı değer kontrolü
def check_outlier(dataframe, col_name):
    low_limit, up_limit = outlier_thresholds(dataframe, col_name)
    if dataframe[(dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)].any(axis=None):
        return True
    else:
        return False

# Aykırı değerlerin baskılanması
def replace_with_thresholds(dataframe, variable):
    low_limit, up_limit = outlier_thresholds(dataframe, variable)
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit


# Aykırı Değer Analizi ve Baskılama İşlemi
for col in num_cols:
    print(col, check_outlier(df, col))
    if check_outlier(df, col):
      replace_with_thresholds(df, col)


############################################################################
# Train/Test Ayrımı Öncesi: İki Farklı Ana Veri Seti Oluşturma
# ############################################################################

# 1. Senaryo: Yan Etkilerin (AE_) OLMADIĞI Temiz Veri Seti
ae_cols = [col for col in df.columns if col.startswith("AE_")]
df_no_ae = df.drop(columns=ae_cols).copy()
df_no_ae.shape
df_no_ae.info()

# 2. Senaryo: Yan Etkilerin (AE_) DAHİL Olduğu Orijinal Veri Seti
df_ae = df.copy()
df_ae.shape

# ############################################################################
# Train Ve Test Id'lerini Sadece Bir Kez Üretmek
############################################################################

# Orijinal df üzerinden benzersiz çalışmaları ve hastalık dağılımını alıyoruz

unique_trials = df[["nct_id", "Disease"]].drop_duplicates()

train_trials, test_trials = train_test_split(unique_trials, test_size=0.20, random_state=234,stratify=unique_trials["Disease"])

# ID listelerini sabitliyoruz
train_id = train_trials["nct_id"].tolist()
test_id = test_trials["nct_id"].tolist()

# ############################################################################
# Aynı Id'leri Kullanarak Kulvarları Oluşturma
# ############################################################################

# --- KULVAR 1: AE'SİZ VERİ SETİ  ---
train_df_no_ae = df_no_ae[df_no_ae["nct_id"].isin(train_id)].copy()
test_df_no_ae = df_no_ae[df_no_ae["nct_id"].isin(test_id)].copy()

print(train_df_no_ae.shape)
print(test_df_no_ae.shape)

print(train_df_no_ae["nct_id"].nunique())
print(test_df_no_ae["nct_id"].nunique())

set(train_df_no_ae["nct_id"]).intersection(set(test_df_no_ae["nct_id"]))

# --- KULVAR 2: AE'Lİ VERİ SETİ ---
train_df_ae = df_ae[df_ae["nct_id"].isin(train_id)].copy()
test_df_ae = df_ae[df_ae["nct_id"].isin(test_id)].copy()

print(train_df_ae.shape)
print(test_df_ae.shape)

print(train_df_ae["nct_id"].nunique())
print(test_df_ae["nct_id"].nunique())

set(train_df_ae["nct_id"]).intersection(set(test_df_ae["nct_id"]))

######################################################
# Label Encoding & One-Hot Encoding İşlemleri
######################################################

def one_hot_encoder(train_df, test_df, categorical_cols, drop_first=False):
    train_encoded = pd.get_dummies(train_df, columns=categorical_cols, drop_first=drop_first, dtype=int)
    test_encoded = pd.get_dummies(test_df, columns=categorical_cols, drop_first=drop_first, dtype= int)

    missing_cols = set(train_encoded.columns) - set(test_encoded.columns)
    for c in missing_cols:
        test_encoded[c] = 0

    test_encoded = test_encoded[train_encoded.columns]
    assert list(train_encoded.columns) == list(test_encoded.columns)
    return train_encoded, test_encoded


cat_cols = ["Disease", "Phase", "Industry"]

# KULVAR 1: AE'SİZ MODEL İÇİN ENCODING
train_df_no_ae, test_df_no_ae = one_hot_encoder(train_df_no_ae, test_df_no_ae, cat_cols, drop_first=True)

# KULVAR 2: AE'Lİ MODEL İÇİN ENCODING
train_df_ae, test_df_ae = one_hot_encoder(train_df_ae, test_df_ae, cat_cols, drop_first=True)

cat_cols, cat_but_car, num_cols = grab_col_names(train_df_no_ae)
cat_cols, cat_but_car, num_cols = grab_col_names(train_df_ae)

##Model Verisi Oluşturma

############################################################################
# AE'SİZ MODEL
############################################################################

X_train_no_ae = train_df_no_ae.drop(columns=["nct_id", "dwp_all", "dwp_wo_ae", "dwp_sub"])
y_train_no_ae = train_df_no_ae["dwp_all"]

X_test_no_ae = test_df_no_ae.drop(columns=["nct_id", "dwp_all", "dwp_wo_ae", "dwp_sub"])
y_test_no_ae = test_df_no_ae["dwp_all"]

#############################################################################
# AE'Lİ MODEL
#############################################################################

X_train_ae = train_df_ae.drop(columns=["nct_id", "dwp_all", "dwp_wo_ae", "dwp_sub"])
y_train_ae = train_df_ae["dwp_all"]

X_test_ae = test_df_ae.drop(columns=["nct_id", "dwp_all", "dwp_wo_ae", "dwp_sub"])
y_test_ae = test_df_ae["dwp_all"]

##################################
# MODELLEME
##################################

##############################################
# Modeller
##############################################

models = [("LR", Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])),
    ("Ridge", Pipeline([("scaler", StandardScaler()),("model", Ridge())])),
    ("Lasso", Pipeline([("scaler", StandardScaler()),("model", Lasso())])),
    ("ElasticNet", Pipeline([("scaler", StandardScaler()),("model", ElasticNet())])),
    ("KNN", Pipeline([("scaler", StandardScaler()),("model", KNeighborsRegressor())])),
    ("SVR", Pipeline([("scaler", StandardScaler()),("model", SVR())])),
    ("CART", DecisionTreeRegressor(random_state=42)),
    ("RF", RandomForestRegressor(random_state=42)),
    ("GBM", GradientBoostingRegressor(random_state=42)),
    ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=42)),
    ("LightGBM", LGBMRegressor(random_state=42, verbose=-1)),
    ("CatBoost", CatBoostRegressor(random_state=42, verbose=False))
]


##############################################
# GROUP K-FOLD
##############################################

gkf = GroupKFold(n_splits=5)

results = []

scenarios = [
    (
        "Without AE",
        X_train_no_ae,
        y_train_no_ae,
        train_df_no_ae["nct_id"]
    ),
    (
        "With AE",
        X_train_ae,
        y_train_ae,
        train_df_ae["nct_id"]
    )
]


##############################################
# Model Karşılaştırılması
##############################################

for scenario_name, X_train, y_train, groups in scenarios:

    print(f"\n{'='*60}")
    print(f"{scenario_name}")
    print(f"{'='*60}")

    for model_name, model in models:

        scores = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            groups=groups,
            cv=gkf,
            scoring=[
                "neg_mean_squared_error",
                "neg_mean_absolute_error",
                "r2"
            ],
            n_jobs=-1
        )

        rmse = np.mean(np.sqrt(-scores["test_neg_mean_squared_error"]))
        mae = -np.mean(scores["test_neg_mean_absolute_error"])
        r2 = np.mean(scores["test_r2"])

        results.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "RMSE": round(rmse,4),
            "MAE": round(mae,4),
            "R2": round(r2,4)
        })


##############################################
# Sonuçlar
##############################################

results_df = pd.DataFrame(results)
results_df


#######################################################
# Hiperparametre optimizasyonu
#######################################################

rf_params = {
    "n_estimators": [200, 300, 500, 700],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}


gbm_params = {
    "n_estimators": [100, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5],
    "subsample": [0.8, 1.0],
    "min_samples_split": [2, 5]
}

cat_params = {
    "iterations": [300, 500],
    "depth": [4, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "l2_leaf_reg": [3, 5, 7]
}


gkf = GroupKFold(n_splits=5)

def randomized_search(model, params, X_train, y_train, groups):

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=30,
        scoring="neg_root_mean_squared_error",
        cv=gkf,
        random_state=42,
        n_jobs=-1,
        verbose=2
    )

    search.fit(
        X_train,
        y_train,
        groups=groups
    )

    print("="*60)
    print(type(model).__name__)
    print("Best Parameters:")
    print(search.best_params_)
    print("Best CV RMSE:", -search.best_score_)
    print("="*60)

    return search.best_estimator_


#######################################
# AE'SİZ MODEL
#######################################

best_rf_no_ae = randomized_search(
    RandomForestRegressor(random_state=42),
    rf_params,
    X_train_no_ae,
    y_train_no_ae,
    train_df_no_ae["nct_id"]
)

best_gbm_no_ae = randomized_search(
    GradientBoostingRegressor(random_state=42),
    gbm_params,
    X_train_no_ae,
    y_train_no_ae,
    train_df_ae["nct_id"]
)

best_cat_no_ae = randomized_search(
    CatBoostRegressor(
        random_state=42,
        verbose=False
    ),
    cat_params,
    X_train_no_ae,
    y_train_no_ae,
    train_df_ae["nct_id"]
)


models = {
    "Random Forest": best_rf_no_ae,
    "Gradient Boosting": best_gbm_no_ae,
    "CatBoost": best_cat_no_ae
}


results = []

for name, model in models.items():

    pred = model.predict(X_test_no_ae)

    rmse = np.sqrt(mean_squared_error(y_test_no_ae, pred))
    mae = mean_absolute_error(y_test_no_ae, pred)
    r2 = r2_score(y_test_no_ae, pred)

    results.append({
        "Scenario": "Without AE",
        "Model": name,
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3),
        "R2": round(r2, 3)
    })

results_no_ae = pd.DataFrame(results)

#######################################
# AE'Lİ MODEL
#######################################

best_rf_ae = randomized_search(
    RandomForestRegressor(random_state=42),
    rf_params,
    X_train_ae,
    y_train_ae,
    train_df_ae["nct_id"]
)


best_gbm_ae = randomized_search(
    GradientBoostingRegressor(random_state=42),
    gbm_params,
    X_train_ae,
    y_train_ae,
    train_df_ae["nct_id"]
)

best_cat_ae = randomized_search(
    CatBoostRegressor(
        random_state=42,
        verbose=False
    ),
    cat_params,
    X_train_ae,
    y_train_ae,
    train_df_ae["nct_id"]
)


models = {
    "Random Forest": best_rf_ae,
    "Gradient Boosting": best_gbm_ae,
    "CatBoost": best_cat_ae
}

results = []

for name, model in models.items():

    pred = model.predict(X_test_ae)

    rmse = np.sqrt(mean_squared_error(y_test_ae, pred))
    mae = mean_absolute_error(y_test_ae, pred)
    r2 = r2_score(y_test_ae, pred)

    results.append({
        "Scenario": "With AE",
        "Model": name,
        "RMSE": round(rmse,3),
        "MAE": round(mae,3),
        "R2": round(r2,3)
    })

results_ae = pd.DataFrame(results)
results_ae


#######################################
# SONUÇLARIN KARŞILAŞTIRILMASI
#######################################

final_results = pd.concat([results_no_ae, results_ae],ignore_index=True)
final_results


################################################################
# FEATURE IMPORTANCE
################################################################

def plot_importance(model, features, num=len(X_train), save=False):
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': features.columns})
    plt.figure(figsize=(10, 10))
    sns.set(font_scale=1)
    sns.barplot(x="Value", y="Feature", data=feature_imp.sort_values(by="Value", ascending=False)[0:num])
    plt.title('Importance')
    plt.tight_layout()
    plt.show(block=True)
    if save:
        plt.savefig('importances.png')


feature_names = {

    # Trial characteristics
    "Duration.Trial": "Trial Duration",
    "Duration.Treatment": "Treatment Duration",
    "N_total": "Sample Size",
    "GDP_weighted": "Weighted GDP",
    "Age_mean": "Mean Age",


    # Demographics
    "Female_fraction": "Female %",
    "AA_fraction": "African American %",
    "Asian_fraction": "Asian %",
    "Native_fraction": "Native %",

    # Country tiers
    "Tier2_fraction": "Tier 2 Countries %",
    "Tier3_fraction": "Tier 3 Countries %",

    # Adverse events
    "AE_total_serious": "Serious AE-related Drop out",
    "AE_total_other": "Other AE-related Drop out",
    "AE_AST_ALT": "AST/ALT AE- related Drop out",
    "AE_hypertension": "Hypertension AE-related Drop out",
    "AE_URTI": "URTI AE-related Drop out",
    "AE_cough": "Cough AE-related Drop out",
    "AE_bleeding": "Bleeding AE-related Drop out",
    "AE_fatigue": "Fatigue AE-related Drop out",
    "AE_respiratory_failure": "Respiratory Failure AE-related  ",
    "AE_back_pain": "Back Pain AE-related Drop out",
    "AE_headache": "Headache AE-related Drop out",
    "AE_COPD": "COPD AE-related Drop out",
    "AE_muscle_pain": "Muscle Pain AE-related Drop out",
    "AE_abdominal_pain": "Abdominal Pain AE-related Drop out",
    "AE_pyrexia": "Pyrexia AE-related Drop out",
    "AE_nasopharyngitis": "Nazopharyngitis AE-related Drop out",
    "AE_dizziness": "Dizzinesss AE-related Drop out",
    "AE_heart_attack": "Heart Attack AE-related Drop out",
    "AE_heart_failure": "Heart Failure AE-related Drop out",
    "AE_constipation": "Constipetion AE-related Drop out",
    "AE_insomnia": "Insomnia AE-related Drop out",

    # Disease categories
    "Disease_Cancer": "Cancer",
    "Disease_COPD": "COPD",
    "Disease_Cystic Fibrosis": "Cystic Fibrosis",
    "Disease_Fibrosis": "Fibrosis",
    "Disease_Rhinitis": "Rhinitis",
    "Disease_Nasal Polyps": "Nasal Polyps",
    "Disease_PH": "Pulmonary Hypertension",
    "Disease_Sleep Apnea": "Sleep Apnea",
    "Disease_Embolism": "Embolism",
    "Disease_Inf.Disease": "Infectious Disease",

    # Trial phase
    "Phase_Phase 3": "Phase III",
    "Phase_Phase 4": "Phase IV",

    # Industry
    "Industry_Sponsor": "Industry Sponsor",
    "Industry_Not": "Non-Industry"
}


X_train_no_ae_plot = X_train_no_ae.rename(columns=feature_names)
plot_importance(best_cat_no_ae, X_train_no_ae_plot, num=20)
set(X_train_no_ae.columns) - set(feature_names.keys())

X_train_ae_plot = X_train_ae.rename(columns=feature_names)
plot_importance(best_cat_ae, X_train_ae_plot, num=30)

#############################################################################
# SHAP (Model Açıklanabilirlik - Model Explainability)
#############################################################################

#######################################
# AE'SİZ MODEL
#######################################

explainer = shap.TreeExplainer(best_cat_no_ae)
shap_values = explainer.shap_values(X_test_no_ae)
X_test_no_ae_plot = X_test_no_ae.rename(columns=feature_names)

shap.summary_plot(shap_values, X_test_no_ae_plot, show=False)
plt.tight_layout()
plt.show(block=True)

#######################################
# AE'Lİ MODEL
#######################################

explainer = shap.TreeExplainer(best_cat_ae)
shap_values = explainer.shap_values(X_test_ae)
X_test_ae_plot = X_test_ae.rename(columns=feature_names)

shap.summary_plot(shap_values, X_test_ae_plot, show=False)
plt.tight_layout()
plt.show(block=True)

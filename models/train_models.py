"""
Module d'entraînement des modèles de prédiction NBA
Consolide : Random Forest, XGBoost, et Régression Linéaire
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    log_loss, brier_score_loss, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score, f1_score
)
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = Path(__file__).parent / "saved_models"
INPUT_FILE = PROJECT_ROOT / "nba_complete_dataset.csv"
TEST_START_SEASON = 2025

MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
    "home_streak", "away_streak", 
    "elo_diff", "home_last5_pts", "home_last5_allowed",
    "away_last5_pts", "away_last5_allowed",
    "home_star_missing", "away_star_missing"
]
TARGET = "target_home_win"


def load_and_split_data():
    """Charge les données et les divise selon la stratégie temporelle."""
    print("Chargement du dataset complet...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"❌ Erreur : Fichier {INPUT_FILE} introuvable. Lance generate_dataset.py d'abord")
        return None, None, None, None
    
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    
    train_mask = df["season"] < TEST_START_SEASON
    test_mask = df["season"] >= TEST_START_SEASON
    
    X_train = df[train_mask][FEATURES]
    y_train = df[train_mask][TARGET]
    X_test = df[test_mask][FEATURES]
    y_test = df[test_mask][TARGET]
    
    print(f"📉 Train set (2020-2024) : {len(X_train)} matchs")
    print(f"📈 Test set (2025)  : {len(X_test)} matchs")
    
    baseline_acc = y_test.value_counts(normalize=True).max()
    print(f"📊 Baseline (classe majoritaire) : {baseline_acc:.2%}")
    
    return X_train, y_train, X_test, y_test


def check_overfitting(y_train, y_train_pred, y_train_proba, y_test, y_test_pred, y_test_proba, model_name):
    """Vérifie le surapprentissage en comparant les scores train vs test."""
    print(f"\n{'🔍'} DÉTECTION SURAPPRENTISSAGE")
    print(f"{'='*50}")
    
    
    train_acc = accuracy_score(y_train, y_train_pred)
    train_logloss = log_loss(y_train, y_train_proba)
    train_roc_auc = roc_auc_score(y_train, y_train_proba)
    
    
    test_acc = accuracy_score(y_test, y_test_pred)
    test_logloss = log_loss(y_test, y_test_proba)
    test_roc_auc = roc_auc_score(y_test, y_test_proba)
    
    
    print(f"\n📊 Comparaison Train vs Test :")
    print(f"   {'Métrique':<20} {'Train':<12} {'Test':<12} {'Gap':<10}")
    print(f"   {'-'*54}")
    
    acc_gap = train_acc - test_acc
    logloss_gap = train_logloss - test_logloss
    roc_gap = train_roc_auc - test_roc_auc
    
    print(f"   {'Accuracy':<20} {train_acc:.4f}       {test_acc:.4f}       {acc_gap:+.4f}")
    print(f"   {'Log Loss':<20} {train_logloss:.4f}       {test_logloss:.4f}       {logloss_gap:+.4f}")
    print(f"   {'ROC-AUC':<20} {train_roc_auc:.4f}       {test_roc_auc:.4f}       {roc_gap:+.4f}")
    
    # Diagnostic
    print(f"\n⚠️  Diagnostic :")
    if acc_gap > 0.05:  # Gap > 5%
        print(f"   🚨 SURAPPRENTISSAGE DÉTECTÉ ! (Accuracy gap: {acc_gap:.2%})")
    elif acc_gap > 0.02:  # Gap > 2%
        print(f".     Surapprentissage léger mais pas alarmant (Accuracy gap: {acc_gap:.2%})")
    else:
        print(f"   ✅ Très bon ! Généralisation excellente (Accuracy gap: {acc_gap:.2%})")


def print_metrics(y_test, y_pred, y_pred_proba, model_name):
    """Affiche les métriques de performance du modèle."""
    acc = accuracy_score(y_test, y_pred)
    baseline_acc = y_test.value_counts(normalize=True).max()
    
    print(f"\n{'='*50}")
    print(f" RÉSULTATS {model_name.upper()}")
    print(f"{'='*50}")
    print(f"✓ Accuracy            : {acc:.2%}")
    print(f"✓ Baseline            : {baseline_acc:.2%}")
    print(f"✓ Gain vs baseline    : +{(acc - baseline_acc)*100:.1f} points")
    
    try:
        logloss = log_loss(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        r2 = r2_score(y_test, y_pred_proba)
        
        print(f"\n📈 Métriques probabilistes :")
        print(f"   Log Loss          : {logloss:.4f}")
        print(f"   Brier Score       : {brier:.4f}")
        print(f"   ROC-AUC           : {roc_auc:.4f}")
        print(f"   R² Score          : {r2:.4f}")
    except Exception as e:
        print(f"  Erreur calcul métriques : {e}")
    
    print(f"\n{'-'*50}")
    
    cm = confusion_matrix(y_test, y_pred)
    print("\n Matrice de Confusion :")
    print("                Prédit: Away Win  |  Prédit: Home Win")
    print(f"Réel: Away Win     {cm[0,0]:>6}         |     {cm[0,1]:>6}")
    print(f"Réel: Home Win     {cm[1,0]:>6}         |     {cm[1,1]:>6}")
    
    print("\n Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))
    
    return roc_auc


def train_random_forest(X_train, y_train, X_test, y_test):
    """Entraîne un modèle Random Forest avec hyperparameter tuning."""
    print("\n" + "="*50)
    print("🌲 ENTRAÎNEMENT RANDOM FOREST")
    print("="*50)
    
    print("\n🔍 Recherche d'hyperparamètres...")
    
    param_distributions = {
        'n_estimators': [100, 150, 200],
        'max_depth': [5, 7],  # Très limité
        'min_samples_split': [10, 15, 20],  # Beaucoup augmenté
        'min_samples_leaf': [8, 12, 16],  # Très augmenté
        'max_features': ['sqrt'],  # Limité à sqrt
        'class_weight': [None, 'balanced']
    }
    
    rf_base = RandomForestClassifier(random_state=42)
    
    random_search = RandomizedSearchCV(
        rf_base,
        param_distributions,
        n_iter=30,
        cv=5,
        scoring='neg_log_loss',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"\n✅ Meilleurs hyperparamètres trouvés :")
    for param, value in random_search.best_params_.items():
        print(f"   {param}: {value}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Prédictions sur le train set (pour détection surapprentissage)
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1]
    
    # Détection surapprentissage
    check_overfitting(y_train, y_train_pred, y_train_proba, y_test, y_pred, y_pred_proba, "Random Forest")
    
    roc_auc = print_metrics(y_test, y_pred, y_pred_proba, "Random Forest")
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n Top Features par Importance :")
    for f in range(len(FEATURES)):
        print(f"  {f+1:2d}. {FEATURES[indices[f]]:25s} ({importances[indices[f]]:.4f})")
    
    joblib.dump(model, MODELS_DIR / "nba_model_rf.pkl")
    print("💾 Modèle Random Forest sauvegardé sous 'models/saved_models/nba_model_rf.pkl'")
    print(f"\n{'='*50}\n")


def train_xgboost(X_train, y_train, X_test, y_test):
    """Entraîne un modèle XGBoost avec hyperparameter tuning."""
    print("\n" + "="*50)
    print("ENTRAÎNEMENT XGBOOST")
    print("="*50)
    
    print("\n🔍 Recherche d'hyperparamètres XGBoost...")
    
    param_distributions = {
        'n_estimators': [100, 150, 200, 250],
        'max_depth': [3, 5, 7, 9],  # Modéré
        'learning_rate': [0.01, 0.05, 0.1, 0.15],  # Modéré
        'min_child_weight': [1, 3, 5],  # Augmenté légèrement
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2],  # Régularisation légère
        'scale_pos_weight': [1, 1.2, 1.5]
    }
    
    xgb_base = XGBClassifier(random_state=42, eval_metric='logloss')
    
    random_search = RandomizedSearchCV(
        xgb_base,
        param_distributions,
        n_iter=40,
        cv=5,
        scoring='neg_log_loss',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"\n✅ Meilleurs hyperparamètres trouvés :")
    for param, value in random_search.best_params_.items():
        print(f"   {param}: {value}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Prédictions sur le train set (pour détection surapprentissage)
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1]
    
    # Détection surapprentissage
    check_overfitting(y_train, y_train_pred, y_train_proba, y_test, y_pred, y_pred_proba, "XGBoost")
    
    roc_auc = print_metrics(y_test, y_pred, y_pred_proba, "XGBoost")
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nTop Features par Importance :")
    for f in range(len(FEATURES)):
        print(f"  {f+1:2d}. {FEATURES[indices[f]]:25s} ({importances[indices[f]]:.4f})")
    
    joblib.dump(model, MODELS_DIR / "nba_model_xgb.pkl")
    print("💾 Modèle XGBoost sauvegardé sous 'models/saved_models/nba_model_xgb.pkl'")
    print(f"\n{'='*50}\n")


def train_linear_regression(X_train, y_train, X_test, y_test):
    """Entraîne un modèle de Régression Linéaire avec normalisation des features.
    
    Les features sont normalisées avec StandardScaler pour améliorer
    la convergence et l'interprétabilité des coefficients.
    """
    print("\n" + "="*50)
    print("📈 ENTRAÎNEMENT RÉGRESSION LINÉAIRE")
    print("="*50)
    
    # Normalisation des features
    print("\n🔧 Normalisation des features avec StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Validation croisée 5-fold
    print("\n🔍 Validation croisée (5-fold)...")
    model = LinearRegression()
    
    # Obtenir les prédictions en cross-validation
    y_cv_proba = cross_val_predict(model, X_train_scaled, y_train, cv=5)
    y_cv_proba = np.clip(y_cv_proba, 0.0, 1.0)
    y_cv_pred = (y_cv_proba >= 0.5).astype(int)
    
    # Calculer les métriques
    cv_accuracy = accuracy_score(y_train, y_cv_pred)
    cv_logloss = log_loss(y_train, y_cv_proba)
    cv_brier = brier_score_loss(y_train, y_cv_proba)
    cv_roc_auc = roc_auc_score(y_train, y_cv_proba)
    cv_r2 = r2_score(y_train, y_cv_proba)
    
    print("\n📊 Résultats de la validation croisée (5-fold) :")
    print(f"   Accuracy (CV)      : {cv_accuracy:.4f}")
    print(f"   Log Loss (CV)      : {cv_logloss:.4f}")
    print(f"   Brier Score (CV)   : {cv_brier:.4f}")
    print(f"   ROC-AUC (CV)       : {cv_roc_auc:.4f}")
    print(f"   R² Score (CV)      : {cv_r2:.4f}")
    
    # Réentraîner le modèle complet sur le train set
    model.fit(X_train_scaled, y_train)
    
    # Prédictions train et test
    y_train_proba = model.predict(X_train_scaled)
    y_train_proba = np.clip(y_train_proba, 0.0, 1.0)
    y_train_pred = (y_train_proba >= 0.5).astype(int)
    
    y_pred_proba = model.predict(X_test_scaled)
    y_pred_proba = np.clip(y_pred_proba, 0.0, 1.0)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Détection surapprentissage
    check_overfitting(y_train, y_train_pred, y_train_proba, y_test, y_pred, y_pred_proba, "Régression Linéaire")
    
    roc_auc = print_metrics(y_test, y_pred, y_pred_proba, "Régression Linéaire")
    
    # Coefficients
    coefs = np.array(model.coef_)
    order = np.argsort(np.abs(coefs))[::-1]
    
    print("Poids (ordre décroissant) :")
    for idx in order:
        print(f"  {FEATURES[idx]:25s} ({coefs[idx]: .6f})")
    print(f"  intercept                  ({model.intercept_: .6f})")
    
    joblib.dump(model, MODELS_DIR / "nba_model_linear.pkl")
    joblib.dump(scaler, MODELS_DIR / "nba_scaler_linear.pkl")
    print("💾 Modèle linéaire sauvegardé sous 'models/saved_models/nba_model_linear.pkl'")
    print("Scaler sauvegardé sous 'models/saved_models/nba_scaler_linear.pkl'")
    print(f"\n{'='*50}\n")


def main():
    """Menu principal pour entraîner les modèles."""
    print("\n" + "="*60)
    print("🏀 ENTRAÎNEMENT DES MODÈLES DE PRÉDICTION NBA")
    print("="*60)
    
    X_train, y_train, X_test, y_test = load_and_split_data()
    
    if X_train is None:
        return
    
    print("\n🎯 Choisissez le(s) modèle(s) à entraîner :")
    print("  1. Random Forest")
    print("  2. XGBoost")
    print("  3. Régression Linéaire")
    print("  4. Tous les modèles")
    print("  5. Quitter")
    
    choice = input("\nVotre choix (1-5) : ").strip()
    
    if choice == "1":
        train_random_forest(X_train, y_train, X_test, y_test)
    elif choice == "2":
        train_xgboost(X_train, y_train, X_test, y_test)
    elif choice == "3":
        train_linear_regression(X_train, y_train, X_test, y_test)
    elif choice == "4":
        train_random_forest(X_train, y_train, X_test, y_test)
        train_xgboost(X_train, y_train, X_test, y_test)
        train_linear_regression(X_train, y_train, X_test, y_test)
        print("\n✅ Tous les modèles ont été entraînés et sauvegardés !")
    elif choice == "5":
        print("À bientôt ! 👋")
    else:
        print("❌ Choix invalide")


if __name__ == "__main__":
    main()

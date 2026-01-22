import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    log_loss, brier_score_loss, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
INPUT_FILE = "nba_complete_dataset.csv"

def train_xgboost_model():
    print("🧠 Chargement du dataset complet...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"❌ Erreur : Fichier {INPUT_FILE} introuvable. Lance generate_dataset.py d'abord !")
        return

    # Tri temporel strict
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Features
    features = [
        "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
        "home_streak", "away_streak", 
        "elo_diff", "home_last5_pts", "home_last5_allowed",
        "away_last5_pts", "away_last5_allowed",
        "home_star_missing", "away_star_missing"
    ]
    target = "target_home_win"

    # --- STRATÉGIE DE TEST ---
    test_start_season = 2025  
    train_mask = df["season"] < test_start_season
    test_mask = df["season"] >= test_start_season
    
    X_train = df[train_mask][features]
    y_train = df[train_mask][target]
    
    X_test = df[test_mask][features]
    y_test = df[test_mask][target]
    
    print(f"📉 Train set (2020-2024) : {len(X_train)} matchs")
    print(f"📈 Test set (2025)  : {len(X_test)} matchs")
    
    # Baseline pour comparaison
    baseline_acc = y_test.value_counts(normalize=True).max()
    print(f"📊 Baseline (classe majoritaire) : {baseline_acc:.2%}")

    # --- HYPERPARAMETER SEARCH ---
    print("\n🔍 Recherche d'hyperparamètres XGBoost (RandomizedSearchCV)...")
    
    param_distributions = {
        'n_estimators': [100, 150, 200, 250, 300],
        'max_depth': [3, 5, 7, 9, 11],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'min_child_weight': [1, 3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2, 0.5],
        'scale_pos_weight': [1, 1.2, 1.5]  # Pour gérer le léger déséquilibre
    }
    
    xgb_base = XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    random_search = RandomizedSearchCV(
        xgb_base,
        param_distributions,
        n_iter=40,  # 40 combinaisons testées
        cv=3,       # Validation croisée 3-fold sur le train
        scoring='neg_log_loss',  # Optimise le log loss
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"\n✅ Meilleurs hyperparamètres trouvés :")
    for param, value in random_search.best_params_.items():
        print(f"   {param}: {value}")
    
    model = random_search.best_estimator_
    
    # --- ÉVALUATION ---
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probabilités pour la classe 1
    
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*50}")
    print(f"🏆 RÉSULTATS XGBoost")
    print(f"{'='*50}")
    print(f"✓ Accuracy            : {acc:.2%}")
    print(f"✓ Baseline            : {baseline_acc:.2%}")
    print(f"✓ Gain vs baseline    : +{(acc - baseline_acc)*100:.1f} points")
    
    # Métriques probabilistes
    try:
        logloss = log_loss(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\n📈 Métriques probabilistes :")
        print(f"   Log Loss          : {logloss:.4f} (plus faible = mieux)")
        print(f"   Brier Score       : {brier:.4f} (plus faible = mieux)")
        print(f"   ROC-AUC           : {roc_auc:.4f} (plus haut = mieux)")
    except Exception as e:
        print(f"⚠️  Erreur calcul métriques : {e}")
    
    print(f"\n{'-'*50}")
    
    # --- ANALYSE DES ERREURS ---
    cm = confusion_matrix(y_test, y_pred)
    print("\n📊 Matrice de Confusion :")
    print("                Prédit: Away Win  |  Prédit: Home Win")
    print(f"Réel: Away Win     {cm[0,0]:>6}         |     {cm[0,1]:>6}")
    print(f"Réel: Home Win     {cm[1,0]:>6}         |     {cm[1,1]:>6}")
    
    print("\n📋 Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n🔑 Top Features par Importance :")
    for f in range(len(features)):
        print(f"  {f+1:2d}. {features[indices[f]]:25s} ({importances[indices[f]]:.4f})")
    
    # --- VISUALISATIONS ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Feature Importance
    axes[0].barh(range(len(features)), importances[indices][::-1])
    axes[0].set_yticks(range(len(features)))
    axes[0].set_yticklabels([features[i] for i in indices[::-1]])
    axes[0].set_xlabel('Importance')
    axes[0].set_title('Feature Importance (XGBoost)')
    axes[0].grid(axis='x', alpha=0.3)
    
    # 2. Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    axes[1].plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Hasard')
    axes[1].set_xlabel('Taux de Faux Positifs')
    axes[1].set_ylabel('Taux de Vrais Positifs')
    axes[1].set_title('Courbe ROC (XGBoost)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_evaluation_xgboost.png', dpi=150, bbox_inches='tight')
    print("\n💾 Graphiques sauvegardés dans 'model_evaluation_xgboost.png'")
    
    # --- SAUVEGARDE DU MODÈLE ---
    import joblib
    joblib.dump(model, "nba_model_xgboost.pkl")
    print("💾 Modèle XGBoost sauvegardé sous 'nba_model_xgboost.pkl'")
    print(f"\n{'='*50}\n")

if __name__ == "__main__":
    train_xgboost_model()

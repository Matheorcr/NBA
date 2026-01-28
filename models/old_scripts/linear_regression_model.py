import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# --- CONFIGURATION ---
INPUT_FILE = "nba_complete_dataset.csv"
FEATURES = [
    "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
    "home_streak", "away_streak",
    "elo_diff", "home_last5_pts", "home_last5_allowed",
    "away_last5_pts", "away_last5_allowed",
    "home_star_missing", "away_star_missing"
]
TARGET = "target_home_win"
TEST_START_SEASON = 2025
MODEL_PATH = "nba_model_linear.pkl"


def train_linear_regression():
    print("🧠 Chargement du dataset complet...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"❌ Erreur : Fichier {INPUT_FILE} introuvable. Lance generate_dataset.py d'abord !")
        return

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

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_proba = model.predict(X_test)
    y_pred_proba = np.clip(y_pred_proba, 0.0, 1.0)  # borne à [0,1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"🏆 RÉSULTATS RÉGRESSION LINÉAIRE")
    print(f"{'='*50}")
    print(f"✓ Accuracy            : {acc:.2%}")
    print(f"✓ Baseline            : {baseline_acc:.2%}")
    print(f"✓ Gain vs baseline    : +{(acc - baseline_acc)*100:.1f} points")

    try:
        logloss = log_loss(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        rmse = mean_squared_error(y_test, y_pred_proba, squared=False)
        mae = mean_absolute_error(y_test, y_pred_proba)
        r2 = r2_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)

        print(f"\n📈 Métriques probabilistes :")
        print(f"   Log Loss          : {logloss:.4f} (plus faible = mieux)")
        print(f"   Brier Score       : {brier:.4f} (plus faible = mieux)")
        print(f"   ROC-AUC           : {roc_auc:.4f} (plus haut = mieux)")
        print(f"   RMSE              : {rmse:.4f}")
        print(f"   MAE               : {mae:.4f}")
        print(f"   R2                : {r2:.4f}")
        print(f"   F1 (seuil 0.5)    : {f1:.4f}")
    except Exception as e:
        print(f"⚠️  Erreur calcul métriques : {e}")

    print(f"\n{'-'*50}")

    cm = confusion_matrix(y_test, y_pred)
    print("\n📊 Matrice de Confusion :")
    print("                Prédit: Away Win  |  Prédit: Home Win")
    print(f"Réel: Away Win     {cm[0,0]:>6}         |     {cm[0,1]:>6}")
    print(f"Réel: Home Win     {cm[1,0]:>6}         |     {cm[1,1]:>6}")

    print("\n📋 Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))

    coefs = np.array(model.coef_)
    order = np.argsort(np.abs(coefs))[::-1]
    print("\n🔑 Poids (ordre décroissant) :")
    for idx in order:
        print(f"  {FEATURES[idx]:25s} ({coefs[idx]: .6f})")
    print(f"  intercept                  ({model.intercept_: .6f})")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].barh(range(len(FEATURES)), np.abs(coefs)[order][::-1])
    axes[0].set_yticks(range(len(FEATURES)))
    axes[0].set_yticklabels([FEATURES[i] for i in order[::-1]])
    axes[0].set_xlabel('|poids|')
    axes[0].set_title('Influence des variables (linéaire)')
    axes[0].grid(axis='x', alpha=0.3)

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    axes[1].plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Hasard')
    axes[1].set_xlabel('Taux de Faux Positifs')
    axes[1].set_ylabel('Taux de Vrais Positifs')
    axes[1].set_title('Courbe ROC')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('model_evaluation_linear.png', dpi=150, bbox_inches='tight')
    print("\n💾 Graphiques sauvegardés dans 'model_evaluation_linear.png'")

    joblib.dump(model, MODEL_PATH)
    print(f"💾 Modèle linéaire sauvegardé sous '{MODEL_PATH}'")
    print(f"\n{'='*50}\n")


if __name__ == "__main__":
    train_linear_regression()

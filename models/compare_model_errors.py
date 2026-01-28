import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score

# --- CONFIGURATION ---
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = Path(__file__).parent / "saved_models"
INPUT_FILE = PROJECT_ROOT / "nba_complete_dataset.csv"
MODEL_LINEAR = MODELS_DIR / "nba_model_linear.pkl"
MODEL_RF = MODELS_DIR / "nba_model_rf.pkl"
MODEL_XGB = MODELS_DIR / "nba_model_xgb.pkl"

FEATURES = [
    "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
    "home_streak", "away_streak",
    "elo_diff", "home_last5_pts", "home_last5_allowed",
    "away_last5_pts", "away_last5_allowed",
    "home_star_missing", "away_star_missing"
]
TARGET = "target_home_win"
TEST_START_SEASON = 2025


def compare_errors():
    print("🔍 Comparaison des erreurs entre modèles...\n")
    
    # Chargement dataset
    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    
    test_mask = df["season"] >= TEST_START_SEASON
    df_test = df[test_mask].copy()
    
    X_test = df_test[FEATURES]
    y_test = df_test[TARGET]
    
    print(f"📈 Test set (2025) : {len(X_test)} matchs\n")
    
    # Chargement des modèles
    models = {}
    try:
        models['Linear'] = joblib.load(MODEL_LINEAR)
        print(f"✅ Modèle linéaire chargé")
    except FileNotFoundError:
        print(f"⚠️  Modèle linéaire non trouvé")
    
    try:
        models['RandomForest'] = joblib.load(MODEL_RF)
        print(f"✅ Modèle Random Forest chargé")
    except FileNotFoundError:
        print(f"⚠️  Modèle Random Forest non trouvé")
    
    try:
        models['XGBoost'] = joblib.load(MODEL_XGB)
        print(f"✅ Modèle XGBoost chargé")
    except FileNotFoundError:
        print(f"⚠️  Modèle XGBoost non trouvé")
    
    if len(models) == 0:
        print("\n❌ Aucun modèle trouvé. Lance d'abord les scripts d'entraînement.")
        return
    
    # Prédictions
    predictions = {}
    print("\n🎯 Génération des prédictions...\n")
    
    for name, model in models.items():
        if name == 'Linear':
            y_pred_proba = model.predict(X_test)
            y_pred_proba = np.clip(y_pred_proba, 0.0, 1.0)
            y_pred = (y_pred_proba >= 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        predictions[name] = {
            'pred': y_pred,
            'proba': y_pred_proba
        }
        acc = accuracy_score(y_test, y_pred)
        print(f"  {name:15s} Accuracy: {acc:.2%}")
    
    # Analyse des erreurs
    df_test['true_label'] = y_test.values
    
    for name, pred_dict in predictions.items():
        df_test[f'{name}_pred'] = pred_dict['pred']
        df_test[f'{name}_proba'] = pred_dict['proba']
        df_test[f'{name}_error'] = (df_test['true_label'] != pred_dict['pred']).astype(int)
    
    # Statistiques d'erreurs
    print("\n" + "="*60)
    print("📊 ANALYSE DES ERREURS")
    print("="*60)
    
    error_cols = [f'{name}_error' for name in models.keys()]
    total_errors = {name: df_test[f'{name}_error'].sum() for name in models.keys()}
    
    print("\n🔢 Nombre d'erreurs par modèle:")
    for name, n_errors in total_errors.items():
        print(f"  {name:15s} : {n_errors:3d} erreurs ({n_errors/len(df_test)*100:.1f}%)")
    
    # Erreurs communes
    if len(models) >= 2:
        print("\n🔗 Erreurs communes:")
        model_names = list(models.keys())
        
        if len(models) == 2:
            name1, name2 = model_names
            common = ((df_test[f'{name1}_error'] == 1) & (df_test[f'{name2}_error'] == 1)).sum()
            only_1 = ((df_test[f'{name1}_error'] == 1) & (df_test[f'{name2}_error'] == 0)).sum()
            only_2 = ((df_test[f'{name1}_error'] == 0) & (df_test[f'{name2}_error'] == 1)).sum()
            
            print(f"\n  Erreurs communes {name1} ∩ {name2}: {common}")
            print(f"  Erreurs seulement {name1}: {only_1}")
            print(f"  Erreurs seulement {name2}: {only_2}")
            
        elif len(models) == 3:
            name1, name2, name3 = model_names
            all_three = ((df_test[f'{name1}_error'] == 1) & 
                        (df_test[f'{name2}_error'] == 1) & 
                        (df_test[f'{name3}_error'] == 1)).sum()
            
            pair_12 = ((df_test[f'{name1}_error'] == 1) & (df_test[f'{name2}_error'] == 1)).sum()
            pair_13 = ((df_test[f'{name1}_error'] == 1) & (df_test[f'{name3}_error'] == 1)).sum()
            pair_23 = ((df_test[f'{name2}_error'] == 1) & (df_test[f'{name3}_error'] == 1)).sum()
            
            print(f"\n  Erreurs communes aux 3 modèles: {all_three}")
            print(f"  Erreurs communes {name1} ∩ {name2}: {pair_12}")
            print(f"  Erreurs communes {name1} ∩ {name3}: {pair_13}")
            print(f"  Erreurs communes {name2} ∩ {name3}: {pair_23}")
    
    # Exemples de matchs avec erreurs
    print("\n" + "="*60)
    print("🎮 EXEMPLES DE MATCHS MAL PRÉDITS")
    print("="*60)
    
    # Erreurs communes à tous
    if len(models) == 3:
        all_wrong_mask = (df_test[error_cols[0]] == 1)
        for col in error_cols[1:]:
            all_wrong_mask = all_wrong_mask & (df_test[col] == 1)
        
        df_all_wrong = df_test[all_wrong_mask]
        
        if len(df_all_wrong) > 0:
            print(f"\n❌ Matchs où TOUS les modèles se trompent ({len(df_all_wrong)} matchs):\n")
            
            display_cols = ['date', 'home_team', 'away_team', 'true_label'] + \
                          [f'{name}_pred' for name in models.keys()] + \
                          [f'{name}_proba' for name in models.keys()]
            
            for idx, row in df_all_wrong.head(10).iterrows():
                winner = "HOME" if row['true_label'] == 1 else "AWAY"
                print(f"📅 {row['date'].strftime('%Y-%m-%d')} | {row['home_team']} vs {row['away_team']}")
                print(f"   Vainqueur réel: {winner}")
                for name in models.keys():
                    pred_label = "HOME" if row[f'{name}_pred'] == 1 else "AWAY"
                    print(f"   {name:15s} → {pred_label} (proba: {row[f'{name}_proba']:.2%})")
                print()
        else:
            print("\n✅ Aucun match où tous les modèles se trompent ensemble!")
    
    # Matchs où seul un modèle se trompe
    if len(models) >= 2:
        print("\n" + "-"*60)
        for name in models.keys():
            only_this_wrong = (df_test[f'{name}_error'] == 1)
            for other_name in models.keys():
                if other_name != name:
                    only_this_wrong = only_this_wrong & (df_test[f'{other_name}_error'] == 0)
            
            df_unique_errors = df_test[only_this_wrong]
            
            if len(df_unique_errors) > 0:
                print(f"\n🎯 Erreurs UNIQUES à {name} ({len(df_unique_errors)} matchs):\n")
                for idx, row in df_unique_errors.head(5).iterrows():
                    winner = "HOME" if row['true_label'] == 1 else "AWAY"
                    pred_label = "HOME" if row[f'{name}_pred'] == 1 else "AWAY"
                    print(f"📅 {row['date'].strftime('%Y-%m-%d')} | {row['home_team']} vs {row['away_team']}")
                    print(f"   Vainqueur réel: {winner} | {name} prédit: {pred_label} (proba: {row[f'{name}_proba']:.2%})")
                    print()
    
    output_cols = ['date', 'home_team', 'away_team', 'season', 'true_label'] + \
                  [f'{name}_pred' for name in models.keys()] + \
                  [f'{name}_proba' for name in models.keys()] + \
                  [f'{name}_error' for name in models.keys()]
    
    output_path = PROJECT_ROOT / 'model_errors_comparison.csv'
    df_test[output_cols].to_csv(output_path, index=False)
    print(f"\n💾 Résultats détaillés sauvegardés dans 'model_errors_comparison.csv'")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    compare_errors()

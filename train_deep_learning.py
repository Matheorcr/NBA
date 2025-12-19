import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss
import joblib # Pour sauvegarder le scaler

# --- CONFIGURATION ---
INPUT_FILE = "nba_complete_dataset.csv"

def train_neural_network():
    print("🧠 Initialisation du Réseau de Neurones Profond (Deep Learning)...")
    
    # 1. Chargement
    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    features = [
        "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
        "home_streak", "away_streak", 
        "elo_diff", "home_last5_pts", "home_last5_allowed",
        "away_last5_pts", "away_last5_allowed",
        "home_star_missing", "away_star_missing"
    ]
    target = "target_home_win"

    # 2. Séparation Train (2020-2023) / Test (2024-2025)
    train_mask = df["season"] < 2024
    test_mask = df["season"] >= 2024
    
    X_train = df[train_mask][features]
    y_train = df[train_mask][target]
    X_test = df[test_mask][features]
    y_test = df[test_mask][target]

    print(f"📉 Train set : {len(X_train)} | 📈 Test set : {len(X_test)}")

    # 3. MISE À L'ÉCHELLE (CRUCIAL pour le Deep Learning)
    # Les réseaux de neurones détestent quand une variable est à 1500 (Elo) et l'autre à 0 (Star missing)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # On sauvegarde le scaler pour l'utiliser lors des prédictions futures
    joblib.dump(scaler, "nba_scaler.pkl")

    # 4. Architecture de la "Boîte Noire"
    model = keras.Sequential([
        # Couche d'entrée
        layers.Input(shape=(len(features),)),
        
        # Couche cachée 1 : 64 neurones, activation ReLU (standard)
        layers.Dense(64, activation='relu'),
        # Dropout : On "éteint" 30% des neurones au hasard pour forcer la robustesse
        layers.Dropout(0.3),
        
        # Couche cachée 2
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        
        # Couche cachée 3
        layers.Dense(16, activation='relu'),
        
        # Couche de sortie : 1 seul neurone (0 ou 1) avec Sigmoid (Probabilité)
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam', # Le meilleur optimiseur généraliste
        loss='binary_crossentropy', # Fonction de perte pour victoire/défaite
        metrics=['accuracy']
    )

    # 5. Entraînement
    print("\n🏋️ Entraînement en cours...")
    
    # Early Stopping : Si le modèle ne progresse plus pendant 10 époques, on arrête
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True
    )

    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=100, # Max essais
        batch_size=32, # On apprend par paquets de 32 matchs
        callbacks=[early_stopping],
        verbose=1
    )

    # 6. Évaluation
    print("\n🧪 Évaluation finale...")
    y_prob = model.predict(X_test_scaled) # Donne des probas (ex: 0.65)
    y_pred = (y_prob > 0.5).astype(int)   # Convertit en 0 ou 1

    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_prob)

    print(f"\n🏆 ACCURACY (Précision pure) : {acc:.2%}")
    print(f"📉 LOG LOSS (Confiance)      : {loss:.4f}")
    
    # Note : Pour un bookmaker, le Log Loss est souvent plus important que l'Accuracy.
    # Un Log Loss bas veut dire que le modèle est "sûr de lui" quand il a raison.

    # Sauvegarde
    model.save("nba_deep_model.keras")
    print("💾 Modèle sauvegardé : nba_deep_model.keras")

if __name__ == "__main__":
    train_neural_network()
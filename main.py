#!/usr/bin/env python3
"""
🏀 NBA PREDICTION SYSTEM - POINT D'ENTRÉE PRINCIPAL
Pipeline complet : Données → Modèles → Prédictions → Application
"""
import os
import sys
import subprocess
from pathlib import Path


def run_command(script_path, description):
    """Lance un script Python avec gestion d'erreurs."""
    print(f"\n{'='*60}")
    print(f"▶️  {description}")
    print(f"{'='*60}\n")
    
    project_root = Path(__file__).parent
    
    try:
        result = subprocess.run([sys.executable, str(script_path)], cwd=project_root)
        if result.returncode != 0:
            print(f"\n⚠️  Le script s'est terminé avec des erreurs")
            return False
        return True
    except Exception as e:
        print(f"\n❌ Erreur lors de l'exécution : {e}")
        return False


def main_menu():
    """Menu principal interactif."""
    print("\n" + "="*60)
    print("🏀 NBA PREDICTION SYSTEM - MENU PRINCIPAL")
    print("="*60)
    
    project_root = Path(__file__).parent
    data_dir = project_root / "data"
    models_dir = project_root / "models"
    
    print("\n📊 GESTION DES DONNÉES :")
    print("  1. Générer/mettre à jour le dataset")
    print("  2. Ajouter les features de données")
    
    print("\n🤖 ENTRAÎNEMENT DES MODÈLES :")
    print("  3. Entraîner les modèles (menu interactif)")
    print("  4. Comparer les erreurs des modèles")
    
    print("\n🎯 PRÉDICTIONS & APPLICATION :")
    print("  5. Lancer l'app Streamlit")
    
    print("\n⚙️  UTILITAIRES :")
    print("  6. Voir l'état du projet")
    print("  0. Quitter")
    
    choice = input("\nVotre choix (0-6) : ").strip()
    
    if choice == "1":
        print("\n📚 Génération du dataset...")
        run_command(data_dir / "generate_dataset.py", "Génération du dataset complet")
        
    elif choice == "2":
        print("\n🔧 Ajout des features...")
        run_command(data_dir / "data_features.py", "Extraction et ajout des features")
        
    elif choice == "3":
        print("\n🤖 Menu d'entraînement des modèles...")
        run_command(models_dir / "train_models.py", "Entraînement des modèles")
        
    elif choice == "4":
        print("\n📊 Comparaison des erreurs...")
        run_command(models_dir / "compare_model_errors.py", "Analyse comparative des erreurs")
        
    elif choice == "5":
        print("\n🎯 Lancement de l'application Streamlit...")
        try:
            venv_python = project_root / ".venv" / "bin" / "python"
            if venv_python.exists():
                subprocess.run([str(venv_python), "-m", "streamlit", "run", str(project_root / "app_nba.py")])
            else:
                subprocess.run([sys.executable, "-m", "streamlit", "run", str(project_root / "app_nba.py")])
        except Exception as e:
            print(f"❌ Erreur lors du lancement : {e}")
            print("💡 Essayez manuellement : streamlit run app_nba.py")
        
    elif choice == "6":
        print("\n📋 ÉTAT DU PROJET :")
        print("\n📂 Structure des dossiers :")
        print(f"   ├── data/")
        print(f"   │   ├── generate_dataset.py")
        print(f"   │   ├── data_features.py")
        print(f"   │   ├── fix_stars_final.py")
        print(f"   │   ├── config_stars.py")
        print(f"   │   └── datasets/ (CSV)")
        print(f"   ├── models/")
        print(f"   │   ├── train_models.py (consolidé)")
        print(f"   │   ├── compare_model_errors.py")
        print(f"   │   └── saved_models/ (PKL)")
        print(f"   ├── predictions/")
        print(f"   ├── app_nba.py (Streamlit)")
        print(f"   └── main.py (ce fichier)")
        
        print(f"\n✅ Fichiers de données :")
        datasets = list(project_root.glob("*.csv"))
        for f in datasets[:5]:
            print(f"   - {f.name}")
        if len(datasets) > 5:
            print(f"   ... et {len(datasets) - 5} autres fichiers CSV")
        
        print(f"\n✅ Modèles entraînés :")
        models = list(project_root.glob("*.pkl"))
        for f in models:
            print(f"   - {f.name}")
        
    elif choice == "0":
        print("\n👋 Au revoir !")
        sys.exit(0)
        
    else:
        print("\n❌ Choix invalide. Réessayez.")
    
    input("\nAppuyez sur Entrée pour continuer...")
    main_menu()


if __name__ == "__main__":
    main_menu()

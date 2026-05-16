"""
Model Trainer
Script entraînement Random Forest
À EXÉCUTER HORS LIGNE (pas en production)

USAGE:
    python -m app.ml.model_trainer --dataset data/training_dataset.csv
"""
import pickle
import json
import argparse  
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd

from app.core.config import settings
from app.core.constants import (
    RF_CLASS_WEIGHT,
    RF_MAX_DEPTH,
    RF_MAX_FEATURES,
    RF_MIN_SAMPLES_LEAF,
    RF_MIN_SAMPLES_SPLIT,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
    STATE_PRIORITY,
)


def _build_event_code_mapping(event_codes: pd.Series) -> dict[str, int]:
    """
    Construit un mapping déterministe event_code -> entier à partir du dataset.
    Le mapping est sauvegardé avec le modèle pour être réutilisé en inference.
    """
    unique_codes = sorted(event_codes.astype(str).unique().tolist())
    return {code: idx for idx, code in enumerate(unique_codes, start=1)}


def _encode_dataset_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Produit les colonnes encodées attendues par le modèle à partir d'un dataset brut.

    Accepte:
    - event_code + machine_state (raw)
    - event_code_encoded + machine_state_encoded (déjà préparées)
    """
    df = df.copy()
    event_code_mapping: dict[str, int] = {}

    if 'event_code_encoded' not in df.columns:
        if 'event_code' not in df.columns:
            raise ValueError(
                "Dataset must contain either 'event_code_encoded' or 'event_code'"
            )

        event_code_mapping = _build_event_code_mapping(df['event_code'])
        df['event_code_encoded'] = df['event_code'].map(event_code_mapping)
    else:
        # Si le dataset est déjà encodé, on laisse la colonne telle quelle.
        if 'event_code' in df.columns:
            event_code_mapping = _build_event_code_mapping(df['event_code'])

    if 'machine_state_encoded' not in df.columns:
        if 'machine_state' not in df.columns:
            raise ValueError(
                "Dataset must contain either 'machine_state_encoded' or 'machine_state'"
            )

        df['machine_state_encoded'] = df['machine_state'].map(
            lambda state: STATE_PRIORITY.get(state, 0)
        )

    return df, event_code_mapping


def train_model(dataset_path: str):
    """
    Entraîne Random Forest depuis dataset CSV
    
    Args:
        dataset_path: Chemin vers dataset.csv
    """
    
    # ═══════════════════════════════════════════════════════════
    # VALIDATION DATASET *
    # ═══════════════════════════════════════════════════════════
    
    # Vérifier fichier existe
    dataset_file = Path(dataset_path)
    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}\n"
            f"Please create this file first or specify correct path."
        )
    
    # Charger dataset
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError("Dataset is empty. Provide a non-empty CSV file.")

    df, event_code_mapping = _encode_dataset_columns(df)
    
    # Features (16 colonnes)
    feature_columns = [
        'event_code_encoded', 'machine_state_encoded', 'current_speed_ratio',
        'occurrences_last_1h', 'critical_alarm_active', 'active_alarms_count',
        'tank_level', 'minutes_in_current_stop', 'reject_rate', 'cip_active',
        'temp_top_deviation', 'temp_bottom_deviation', 'temp_steril_max',
        'sterilization_active', 'speed_trend_15min'
    ]
    
    required_columns = feature_columns + ['label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        null_counts = df[required_columns].isnull().sum()
        null_counts = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            f"Dataset contains null values in required columns: {null_counts}"
        )

    # Force numeric conversion early to fail fast on malformed datasets.
    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors='raise')
    df['label'] = pd.to_numeric(df['label'], errors='raise').astype(int)

    class_counts = df['label'].value_counts()
    if (class_counts < 2).any():
        raise ValueError(
            "Each class must have at least 2 samples for stratified split. "
            f"Current class counts: {class_counts.to_dict()}"
        )

    print(f" Dataset loaded: {len(df)} samples")
    print(f"   Class distribution: {class_counts.to_dict()}")
    
    # ═══════════════════════════════════════════════════════════
    # ENTRAÎNEMENT
    # ═══════════════════════════════════════════════════════════
    
    X = df[feature_columns].values
    y = df['label'].values  # 0, 1, ou 2
    
    # Split train/test
    seed = RF_RANDOM_STATE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    
    # Entraîner Random Forest
    model = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        max_features=RF_MAX_FEATURES,
        min_samples_split=RF_MIN_SAMPLES_SPLIT,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        class_weight=RF_CLASS_WEIGHT,  # CRUCIAL
        random_state=seed,
        n_jobs=-1  # Utiliser tous les CPU
    )
    
    print("\n Training Random Forest...")
    print(f"   n_estimators={RF_N_ESTIMATORS}")
    print(f"   max_depth={RF_MAX_DEPTH}")
    print(f"   class_weight={RF_CLASS_WEIGHT}")
    
    model.fit(X_train, y_train)
    
    print(" Training complete!")
    
    # ═══════════════════════════════════════════════════════════
    # ÉVALUATION
    # ═══════════════════════════════════════════════════════════
    
    y_pred = model.predict(X_test)
    
    class_labels = sorted(df['label'].unique().tolist())
    target_names = [f"Label {label}" for label in class_labels]

    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(
        classification_report(
            y_test,
            y_pred,
            labels=class_labels,
            target_names=target_names,
            zero_division=0
        )
    )
    
    print("\n" + "="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    
    # Affichage formaté confusion matrix
    print("\nPredicted →")
    print("Actual ↓    ", end="")
    for label in class_labels:
        print(f"Label {label:>6}", end="")
    print()
    
    for i, label in enumerate(class_labels):
        print(f"Label {label:<6}", end="")
        for j in range(len(class_labels)):
            print(f"{cm[i][j]:>12}", end="")
        print()

    confusion_matrix_df = pd.DataFrame(
        cm,
        index=[f"Actual_{label}" for label in class_labels],
        columns=[f"Predicted_{label}" for label in class_labels],
    )

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n" + "="*60)
    print(f"ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("="*60)
    
    # ═══════════════════════════════════════════════════════════
    # IMPORTANCE FEATURES
    # ═══════════════════════════════════════════════════════════
    
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE (Top 10)")
    print("="*60)
    print(feature_importance.head(10).to_string(index=False))
    
    # ═══════════════════════════════════════════════════════════
    # SAUVEGARDE MODÈLE + MÉTADONNÉES
    # ═══════════════════════════════════════════════════════════
    
    # Sauvegarder modèle
    model_path = Path(settings.ML_MODEL_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    confusion_matrix_path = model_path.with_name(
        f"{model_path.stem}_confusion_matrix.csv"
    )
    confusion_matrix_df.to_csv(confusion_matrix_path, index=True)

    confusion_matrix_png_path = model_path.with_name(
        f"{model_path.stem}_confusion_matrix.png"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(class_labels)),
        yticks=range(len(class_labels)),
        xticklabels=[f"Label {label}" for label in class_labels],
        yticklabels=[f"Label {label}" for label in class_labels],
        ylabel='Actual',
        xlabel='Predicted',
        title='Confusion Matrix - Random Forest',
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], 'd'),
                ha='center',
                va='center',
                color='white' if cm[i, j] > threshold else 'black'
            )

    fig.tight_layout()
    fig.savefig(confusion_matrix_png_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    # Sauvegarder métadonnées
    metadata_path = model_path.with_suffix('.metadata.json')
    metadata = {
        'model_type': 'RandomForestClassifier',
        'feature_columns': feature_columns,
        'label_classes': class_labels,
        'dataset_path': str(dataset_path),
        'n_samples': int(len(df)),
        'n_features': int(len(feature_columns)),
        'train_size': int(len(X_train)),
        'test_size': int(len(X_test)),
        'accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_path': str(confusion_matrix_path),
        'confusion_matrix_png_path': str(confusion_matrix_png_path),
        'class_distribution': class_counts.to_dict(),
        'event_code_mapping': event_code_mapping,
        'machine_state_mapping': STATE_PRIORITY,
        'model_params': model.get_params()
    }

    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n Model saved to: {model_path}")
    print(f" Confusion matrix saved to: {confusion_matrix_path}")
    print(f" Confusion matrix PNG saved to: {confusion_matrix_png_path}")
    print(f" Metadata saved to: {metadata_path}")
    print("\n Training pipeline complete!")


def main():
    """
    Point d'entrée CLI
    """
    parser = argparse.ArgumentParser(
        description='Entraîner Random Forest pour classification criticité'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='data/training_dataset.csv',
        help='Chemin vers dataset CSV (défaut: data/training_dataset.csv)'
    )
    
    args = parser.parse_args()
    
    try:
        train_model(args.dataset)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == '__main__':
    main()  # ← CHANGEMENT ICI
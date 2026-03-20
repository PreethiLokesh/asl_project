"""
ULTIMATE TRAINING SCRIPT FOR MAXIMUM ACCURACY
Deep Transformer + Attention + Regularization
Target: 98-99%+ accuracy
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),  # GELU activation
            layers.Dropout(rate),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def create_ultimate_model(input_dim, num_classes):
    """
    Ultimate architecture for maximum accuracy
    Deep network with multiple transformer blocks
    """
    inputs = layers.Input(shape=(input_dim,))

    # Initial dense layers with batch normalization
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(0.001))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('gelu')(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('gelu')(x)
    x = layers.Dropout(0.25)(x)

    # Reshape for transformer
    x = layers.Reshape((16, 8))(x)  # 128 features -> 16x8 sequence

    # Multiple transformer blocks for deeper learning
    x = TransformerBlock(embed_dim=8, num_heads=4, ff_dim=64, rate=0.15)(x)
    x = TransformerBlock(embed_dim=8, num_heads=4, ff_dim=64, rate=0.15)(x)

    # Global pooling
    x = layers.GlobalAveragePooling1D()(x)

    # Final dense layers
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('gelu')(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation='gelu')(x)

    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs=inputs, outputs=outputs,
                        name='UltimateSignLanguageModel')

    return model


class CustomLearningRateScheduler(keras.callbacks.Callback):
    """Custom learning rate scheduler with warmup"""

    def __init__(self, initial_lr=0.001, warmup_epochs=5):
        super().__init__()
        self.initial_lr = initial_lr
        self.warmup_epochs = warmup_epochs

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.initial_lr * (epoch + 1) / self.warmup_epochs
        else:
            lr = self.initial_lr * 0.95 ** (epoch - self.warmup_epochs)

        # Fix for TensorFlow 2.x compatibility
        self.model.optimizer.learning_rate.assign(lr)
        print(f"\nEpoch {epoch+1}: Learning rate = {lr:.6f}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path='confusion_matrix.png'):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")


def train_ultimate_model(csv_path='landmarks_ultimate.csv',
                         model_save_path='sign_language_ultimate.h5',
                         batch_size=64,
                         epochs=150):
    """
    Train ultimate model with all advanced techniques
    """
    print("="*70)
    print("ULTIMATE MODEL TRAINING")
    print("="*70)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv(csv_path)

    # Remove problematic classes
    print(f"Total samples before filtering: {len(df)}")
    df = df[df['label'] != 'nothing']
    print(f"Total samples after filtering: {len(df)}")

    X = df.iloc[:, :-1].values
    y = df['label'].values

    print(f"Feature dimensions: {X.shape}")

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    np.save('label_classes_ultimate.npy', label_encoder.classes_)
    print(
        f"\nClasses ({len(label_encoder.classes_)}): {label_encoder.classes_}")

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
    )

    # Further split training into train/validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    print(f"\nDataset split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Testing: {len(X_test)} samples")

    # Create model
    print("\nCreating ultimate model...")
    model = create_ultimate_model(X.shape[1], len(label_encoder.classes_))

    # Compile with advanced optimizer
    initial_lr = 0.001
    optimizer = keras.optimizers.experimental.AdamW(
        learning_rate=initial_lr,
        weight_decay=0.0001  # L2 regularization in optimizer
    )

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=25,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # Train
    print("\n" + "="*70)
    print("TRAINING STARTED")
    print("="*70)
    print("Target: 98-99%+ accuracy")
    print("This will take 15-25 minutes...\n")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Final evaluation on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✓ TEST ACCURACY: {test_acc*100:.2f}%")
    print(f"✓ TEST LOSS: {test_loss:.4f}")

    # Predictions for confusion matrix
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Classification report
    print("\n" + "="*70)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_test, y_pred_classes,
                                target_names=label_encoder.classes_,
                                digits=4))

    # Per-class accuracy
    print("\nPer-class accuracy:")
    for i, class_name in enumerate(label_encoder.classes_):
        mask = y_test == i
        if np.sum(mask) > 0:
            class_acc = np.mean(y_pred_classes[mask] == i)
            print(f"  {class_name}: {class_acc*100:.2f}%")

    # Plot training history
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Train', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Train', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], linewidth=2, color='red')
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.yscale('log')
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history_ultimate.png', dpi=300, bbox_inches='tight')
    print("\n✓ Training history saved to 'training_history_ultimate.png'")

    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred_classes, label_encoder.classes_)

    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"✓ Model saved: {model_save_path}")
    print(f"✓ Labels saved: label_classes_ultimate.npy")
    print(f"✓ Final test accuracy: {test_acc*100:.2f}%")
    print("="*70)

    return model, label_encoder, history


if __name__ == "__main__":
    CSV_PATH = 'landmarks_ultimate.csv'
    MODEL_SAVE_PATH = 'sign_language_ultimate.h5'

    model, encoder, history = train_ultimate_model(
        CSV_PATH,
        MODEL_SAVE_PATH,
        batch_size=64,
        epochs=150
    )

    print("\n" + "="*70)
    print("NEXT STEP:")
    print("="*70)
    print("Run: python realtime_detection_ultimate.py")
    print("="*70)

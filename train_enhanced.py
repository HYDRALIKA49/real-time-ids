import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import os
import json

print("="*70)
print("🎯 ADVANCED INTRUSION DETECTION SYSTEM - ENHANCED TRAINING")
print("="*70)

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('static/img', exist_ok=True)

# Download dataset if not exists
if not os.path.exists('KDDTrain.csv'):
    print("\n📥 Downloading NSL-KDD dataset...")
    urllib.request.urlretrieve(
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.csv',
        'KDDTrain.csv'
    )
    urllib.request.urlretrieve(
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.csv',
        'KDDTest.csv'
    )
    print("✓ Dataset downloaded")

# Load data
print("\n📊 Loading dataset...")
columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

train_df = pd.read_csv('KDDTrain.csv', names=columns)
test_df = pd.read_csv('KDDTest.csv', names=columns)

print(f"Training samples: {len(train_df):,}")
print(f"Testing samples: {len(test_df):,}")

# Enhanced preprocessing - Multi-class classification
print("\n🔧 Enhanced preprocessing...")

# Create attack categories
def categorize_attack(label):
    if label == 'normal':
        return 'normal'
    elif label in ['back', 'land', 'neptune', 'pod', 'smurf', 'teardrop']:
        return 'dos'
    elif label in ['ipsweep', 'nmap', 'portsweep', 'satan']:
        return 'probe'
    elif label in ['buffer_overflow', 'loadmodule', 'perl', 'rootkit']:
        return 'u2r'
    elif label in ['ftp_write', 'guess_passwd', 'imap', 'multihop', 'phf', 'spy', 'warezclient', 'warezmaster']:
        return 'r2l'
    else:
        return 'unknown'

train_df['attack_category'] = train_df['label'].apply(categorize_attack)
test_df['attack_category'] = test_df['label'].apply(categorize_attack)

# Binary classification (normal vs attack)
train_df['binary_label'] = train_df['label'].apply(lambda x: 0 if x == 'normal' else 1)
test_df['binary_label'] = test_df['label'].apply(lambda x: 0 if x == 'normal' else 1)

# Multi-class labels
category_map = {'normal': 0, 'dos': 1, 'probe': 2, 'r2l': 3, 'u2r': 4}
train_df['multi_label'] = train_df['attack_category'].map(category_map)
test_df['multi_label'] = test_df['attack_category'].map(category_map)

print("Attack distribution:")
print(train_df['attack_category'].value_counts())

# Encode categorical features
categorical_cols = ['protocol_type', 'service', 'flag']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col])
    test_df[col] = le.transform(test_df[col])
    label_encoders[col] = le

# Prepare features
feature_cols = [col for col in columns if col not in ['label', 'difficulty']]
X_train = train_df[feature_cols].values
y_train_binary = train_df['binary_label'].values
y_train_multi = train_df['multi_label'].values
X_test = test_df[feature_cols].values
y_test_binary = test_df['binary_label'].values
y_test_multi = test_df['multi_label'].values

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Build enhanced model (Binary classification)
print("\n🏗️ Building enhanced neural network...")

def create_enhanced_model(input_shape):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        
        # First hidden layer
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second hidden layer
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Third hidden layer
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Fourth hidden layer
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(1, activation='sigmoid')
    ])
    return model

# Create and compile model
model = create_enhanced_model((X_train_scaled.shape[1],))

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall(), 
             keras.metrics.AUC(name='auc')]
)

model.summary()

# Callbacks for better training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001, verbose=1),
    ModelCheckpoint('models/best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

# Train model
print("\n🎯 Training enhanced model...")
history = model.fit(
    X_train_scaled, y_train_binary,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# Load best model
best_model = keras.models.load_model('models/best_model.h5')

# Evaluate
print("\n📊 Evaluating model...")
y_pred_prob = best_model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

accuracy = accuracy_score(y_test_binary, y_pred)
precision = precision_score(y_test_binary, y_pred)
recall = recall_score(y_test_binary, y_pred)
f1 = f1_score(y_test_binary, y_pred)

print(f"\n{'='*50}")
print("FINAL RESULTS")
print(f"{'='*50}")
print(f"✅ Accuracy: {accuracy*100:.2f}%")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall: {recall:.4f}")
print(f"✅ F1-Score: {f1:.4f}")

# Save model and preprocessing objects
print("\n💾 Saving model and artifacts...")
best_model.save('models/ids_model.h5')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(label_encoders, 'models/label_encoders.pkl')
joblib.dump(feature_cols, 'models/feature_columns.pkl')

# Save model metadata
model_metadata = {
    'accuracy': float(accuracy),
    'precision': float(precision),
    'recall': float(recall),
    'f1_score': float(f1),
    'features_count': len(feature_cols),
    'training_samples': len(X_train),
    'attack_distribution': train_df['attack_category'].value_counts().to_dict()
}

with open('models/model_metadata.json', 'w') as f:
    json.dump(model_metadata, f, indent=2)

# Generate enhanced visualizations
print("\n📈 Generating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Training history
axes[0,0].plot(history.history['accuracy'], label='Train', linewidth=2)
axes[0,0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
axes[0,0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
axes[0,0].set_xlabel('Epoch')
axes[0,0].set_ylabel('Accuracy')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Loss
axes[0,1].plot(history.history['loss'], label='Train', linewidth=2)
axes[0,1].plot(history.history['val_loss'], label='Validation', linewidth=2)
axes[0,1].set_title('Model Loss', fontsize=12, fontweight='bold')
axes[0,1].set_xlabel('Epoch')
axes[0,1].set_ylabel('Loss')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Confusion Matrix
cm = confusion_matrix(y_test_binary, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,2])
axes[0,2].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
axes[0,2].set_xlabel('Predicted')
axes[0,2].set_ylabel('Actual')
axes[0,2].set_xticklabels(['Normal', 'Attack'])
axes[0,2].set_yticklabels(['Normal', 'Attack'])

# ROC Curve
fpr, tpr, _ = roc_curve(y_test_binary, y_pred_prob)
roc_auc = auc(fpr, tpr)
axes[1,0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
axes[1,0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[1,0].set_xlim([0.0, 1.0])
axes[1,0].set_ylim([0.0, 1.05])
axes[1,0].set_title('ROC Curve', fontsize=12, fontweight='bold')
axes[1,0].set_xlabel('False Positive Rate')
axes[1,0].set_ylabel('True Positive Rate')
axes[1,0].legend(loc="lower right")
axes[1,0].grid(True, alpha=0.3)

# Metrics bar chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']
bars = axes[1,1].bar(metrics, values, color=colors, alpha=0.8)
axes[1,1].set_title('Performance Metrics', fontsize=12, fontweight='bold')
axes[1,1].set_ylim([0, 1])
axes[1,1].set_ylabel('Score')
for bar, val in zip(bars, values):
    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                   f'{val:.3f}', ha='center', fontweight='bold')

# Attack distribution pie chart
attack_counts = train_df['attack_category'].value_counts()
colors_pie = ['#4CAF50', '#f44336', '#FF9800', '#9C27B0', '#2196F3']
axes[1,2].pie(attack_counts.values, labels=attack_counts.index, autopct='%1.1f%%', 
              colors=colors_pie, startangle=90)
axes[1,2].set_title('Attack Distribution in Training Data', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('static/img/training_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Enhanced training complete!")
print(f"🎯 Model saved with {accuracy*100:.2f}% accuracy")
print("📊 Visualizations saved to static/img/")
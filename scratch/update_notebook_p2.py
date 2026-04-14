import nbformat as nbf
import os

notebook_path = "TP6.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# 1. SIFT Extraction and BoVW logic
sift_bovw_code = """
import numpy as np
from sklearn.cluster import KMeans

def extract_sift_features(image_paths):
    sift = cv.SIFT_create()
    descriptors_list = []
    
    for path in tqdm(image_paths, desc="Extracting SIFT features"):
        img = cv.imread(path)
        if img is None: continue
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        if des is not None:
            descriptors_list.append(des)
    return descriptors_list

def build_bovw_dict(descriptors_list, vocab_size=500, sample_size=50000):
    all_descriptors = np.vstack(descriptors_list)
    if all_descriptors.shape[0] > sample_size:
        indices = np.random.choice(all_descriptors.shape[0], sample_size, replace=False)
        all_descriptors = all_descriptors[indices]
    
    kmeans = KMeans(n_clusters=vocab_size, n_init=10, random_state=42)
    kmeans.fit(all_descriptors)
    return kmeans

def generate_histograms(descriptors_list, kmeans):
    vocab_size = kmeans.n_clusters
    histograms = []
    for des in descriptors_list:
        if des is not None:
            words = kmeans.predict(des)
            hist, _ = np.histogram(words, bins=range(vocab_size + 1))
            # Normalize histogram
            hist = hist.astype(float)
            norm = np.linalg.norm(hist)
            if norm > 0:
                hist /= norm
            histograms.append(hist)
        else:
            histograms.append(np.zeros(vocab_size))
    return np.array(histograms)

# Load preprocessed data and build BoVW
preprocessed_images_path = "./TP6/Fish_Dataset/Fish_Dataset/preprocessed_images"
df_preprocessed = df_from_image_folders(preprocessed_images_path)

# Split into train, val, test
train_df, temp_df = train_test_split(df_preprocessed, test_size=0.2, stratify=df_preprocessed['label'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

# Extract descriptors for all
train_descriptors = extract_sift_features(train_df['path'].tolist())
val_descriptors = extract_sift_features(val_df['path'].tolist())
test_descriptors = extract_sift_features(test_df['path'].tolist())

# Build dictionary from training descriptors
print("Building visual vocabulary...")
kmeans_dict = build_bovw_dict(train_descriptors, vocab_size=500)

# Generate histograms
X_train = generate_histograms(train_descriptors, kmeans_dict)
X_val = generate_histograms(val_descriptors, kmeans_dict)
X_test = generate_histograms(test_descriptors, kmeans_dict)

# Prepare labels
label_map = {label: i for i, label in enumerate(sorted(df_preprocessed['label'].unique()))}
y_train = np.array([label_map[l] for l in train_df['label']])
y_val = np.array([label_map[l] for l in val_df['label']])
y_test = np.array([label_map[l] for l in test_df['label']])

# Convert labels to categorical
y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=9)
y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes=9)
y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes=9)

print(f"X_train shape: {X_train.shape}")
"""

# 2. Optuna Optimization Logic
optuna_code = """
import optuna

def objective(trial):
    # Search space
    n_layers = trial.suggest_int('n_layers', 1, 3)
    
    # Specify search range that favors wider initial layers
    # We define the first layer separately to ensure it can be wider
    first_layer_units = trial.suggest_int('units_l0', 512, 1024)
    dropout_rate = trial.suggest_float('dropout', 0.2, 0.5)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(500,))) # vocab_size
    
    # First Layer
    model.add(tf.keras.layers.Dense(first_layer_units, activation='relu'))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dropout(dropout_rate))
    
    # Subsequent layers (narrower or same)
    for i in range(1, n_layers):
        # Allow units to be up to the width of the previous layer
        units = trial.suggest_int(f'units_l{i}', 128, first_layer_units)
        model.add(tf.keras.layers.Dense(units, activation='relu'))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(dropout_rate))
        
    model.add(tf.keras.layers.Dense(9, activation='softmax'))
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Train with early stopping
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
    
    history = model.fit(X_train, y_train_cat, validation_data=(X_val, y_val_cat),
                        epochs=100, batch_size=32, callbacks=[early_stop], verbose=0)
    
    # Return best validation accuracy
    return max(history.history['val_accuracy'])

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

print("Best trial:")
trial = study.best_trial
print(f"  Value: {trial.value}")
print("  Params: ")
for key, value in trial.params.items():
    print(f"    {key}: {value}")
"""

# 3. Final Model Training and Evaluation
final_train_code = """
# Train the best model found by Optuna
best_params = study.best_params

model = tf.keras.Sequential()
model.add(tf.keras.layers.InputLayer(input_shape=(500,)))

# Rebuild with best params
model.add(tf.keras.layers.Dense(best_params['units_l0'], activation='relu'))
model.add(tf.keras.layers.BatchNormalization())
model.add(tf.keras.layers.Dropout(best_params['dropout']))

for i in range(1, best_params['n_layers']):
    model.add(tf.keras.layers.Dense(best_params[f'units_l{i}'], activation='relu'))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dropout(best_params['dropout']))

model.add(tf.keras.layers.Dense(9, activation='softmax'))

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_params['lr']),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Checkpoints and callbacks
checkpoint = tf.keras.callbacks.ModelCheckpoint("./TP6/Fish_Dataset/Fish_Dataset/models/best_sift_model.keras", 
                                                monitor='val_accuracy', save_best_only=True)
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True)

history = model.fit(X_train, y_train_cat, validation_data=(X_val, y_val_cat),
                    epochs=200, batch_size=32, callbacks=[checkpoint, early_stop])

# Evaluation
loss, accuracy = model.evaluate(X_test, y_test_cat)
print(f"Final Test Accuracy: {accuracy:.4f}")
"""

# Find where Section 4 begins and insert BoVW before it, or replace it if it's redundant
new_cells = []
for cell in nb.cells:
    if cell.cell_type == 'markdown' and '## 4. Neural Network (NN) Model Creation:' in cell.source:
        # Insert BoVW cells before this
        new_cells.append(nbf.v4.new_markdown_cell("## 3.5 SIFT and Bag of Visual Words (BoVW)"))
        new_cells.append(nbf.v4.new_code_cell(sift_bovw_code))
    
    # We will replace the CustomDNN parts with Optuna and final training
    if cell.cell_type == 'code' and '@saving.register_keras_serializable()' in cell.source:
        cell.source = optuna_code
    elif cell.cell_type == 'code' and 'model.train(' in cell.source:
        cell.source = final_train_code
    
    # Keep other cells but maybe simplify or skip redundant parts
    new_cells.append(cell)

# Update notebook object
nb.cells = new_cells

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook updated with SIFT, BoVW, and Optuna.")

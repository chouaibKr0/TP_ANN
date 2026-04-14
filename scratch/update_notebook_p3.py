import nbformat as nbf
import os

notebook_path = "TP6.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# 1. Update evaluate_model function
evaluate_bovw_code = """def evaluate_model(
    model, 
    X_test, 
    y_test,
    label_map
) -> None:
    \"\"\"
    Evaluate the model on the test dataset and display performance metrics for BoVW.
    \"\"\"
    predictions = model.predict(X_test)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = y_test

    # Performance Metrics
    accuracy = accuracy_score(true_classes, predicted_classes)
    precision = precision_score(true_classes, predicted_classes, average='macro')  
    recall = recall_score(true_classes, predicted_classes, average='macro') 

    print("Accuracy:", accuracy)
    print("Precision (macro):", precision)
    print("Recall (macro):", recall)

    # Confusion Matrix
    conf_matrix = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(8, 6))
    inv_label_map = {v: k for k, v in label_map.items()}
    labels = [inv_label_map[i] for i in range(len(label_map))]
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45)
    plt.show()

    # Classification Report
    print(classification_report(true_classes, predicted_classes, target_names=labels))
    
    return predicted_classes"""

# 2. Update evaluate call
evaluate_call_code = """predicted_classes = evaluate_model(model, X_test, y_test, label_map)"""

# 3. Update predict_single_image
predict_single_code = """def predict_single_image(model, image_path, kmeans_dict, label_map):
    \"\"\"
    Predict the class of a single image using BoVW features.
    \"\"\"
    image = load_img(image_path)
    plt.imshow(image)
    plt.title(f\"Selected Image: {os.path.basename(image_path)}\")
    plt.axis('off')
    plt.show()
   
    # Preprocess and SIFT
    processed = preprocess(image)
    sift = cv.SIFT_create()
    kp, des = sift.detectAndCompute(cv.cvtColor(processed, cv.COLOR_RGB2GRAY), None)
    
    if des is not None:
        # Histogram
        words = kmeans_dict.predict(des)
        hist, _ = np.histogram(words, bins=range(kmeans_dict.n_clusters + 1))
        hist = hist.astype(float)
        norm = np.linalg.norm(hist)
        if norm > 0: hist /= norm
        hist = np.expand_dims(hist, axis=0)
        
        predictions = model.predict(hist)
        predicted_index = np.argmax(predictions, axis=1)[0] 
        
        inv_label_map = {v: k for k, v in label_map.items()}
        predicted_label = inv_label_map[predicted_index]
        confidence = predictions[0][predicted_index]

        print(f\"Predicted Label: {predicted_label} (Confidence: {confidence:.2f})\")
    else:
        print(\"No SIFT descriptors found for this image.\")"""

# Update the cells
for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'def evaluate_model(' in cell.source:
            cell.source = evaluate_bovw_code
        elif 'evaluate_model(model, test_directory)' in cell.source:
            cell.source = evaluate_call_code
        elif 'def predict_single_image(' in cell.source:
            cell.source = predict_single_code
        elif 'predict_single_image(model, image, test_generator)' in cell.source:
            cell.source = cell.source.replace('predict_single_image(model, image, test_generator)', 'predict_single_image(model, image, kmeans_dict, label_map)')

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook evaluation parts updated.")

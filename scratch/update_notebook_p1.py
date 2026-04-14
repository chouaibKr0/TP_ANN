import nbformat as nbf
import os

notebook_path = "TP6.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Define the new content for the preprocess cell
preprocess_code = """def preprocess(pil_image: Image.Image) -> np.ndarray:
    \"\"\"
    Parameters
    ----------
    pil_image : Image.Image
        The input image to isolate the fish and crop.
        
    Returns
    -------
    np.ndarray
        The preprocessed image as a numpy array.
    \"\"\"
    # Convert PIL to BGR OpenCV image
    image = cv.cvtColor(np.array(pil_image), cv.COLOR_RGB2BGR)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    
    # Apply Gaussian Blur to reduce noise
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    
    # Thresholding using Otsu's method to isolate the fish
    _, thresh = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    
    # Morphological operations to remove small noise
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour (assumed to be the fish)
        c = max(contours, key=cv.contourArea)
        x, y, w, h = cv.boundingRect(c)
        
        # Crop to the bounding box
        cropped_image = image[y:y+h, x:x+w]
        # Convert back to RGB for return
        return cv.cvtColor(cropped_image, cv.COLOR_BGR2RGB)
    
    # Return original if no contours found
    return np.array(pil_image)"""

# Define the new content for process_and_save_images
process_save_code = """def process_and_save_images(df: pd.DataFrame, output_base_dir: str) -> None:
    \"\"\"
    Load, process, and save images organized by labels into respective directories.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'path' and 'label' columns for images and their labels.
    output_base_dir : str
        The base directory where images will be saved, organized by labels.
    \"\"\"
    for index, row in tqdm(df.iterrows(), total=len(df), desc=\"Processing and saving images\"):
        image_path = row['path']
        label = row['label']
        
        # Create class directory
        class_dir = os.path.join(output_base_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        
        # Load and preprocess
        img = load_image(image_path)
        processed = preprocess(img)
        
        # Save processed image
        base_name = os.path.basename(image_path)
        save_path = os.path.join(class_dir, base_name)
        Image.fromarray(processed).save(save_path)"""

# Update the notebook cells
for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'def preprocess' in cell.source and '# TO DO' in cell.source:
            cell.source = preprocess_code
        elif 'def process_and_save_images' in cell.source and '# TO DO' in cell.source:
            cell.source = process_save_code

# Write back to the notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook updated successfully.")

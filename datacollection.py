import os
import shutil

def get_filtered_data(data_dir=None):
    """
    Load and filter PPE detection data
    Returns: tuple of (filtered_images, filtered_labels)
    """
    # Define base directory
    if data_dir is None:
        data_dir = 'C:/Users/bichu/.cache/kagglehub/datasets/mugheesahmad/sh17-dataset-for-ppe-detection/versions/1'
    
    image_dir = os.path.join(data_dir, 'images')
    label_dir = os.path.join(data_dir, 'labels')
    print("Dataset contents:", os.listdir(data_dir))

    # Load and pair images/labels
    images = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
    labels = [os.path.join(label_dir, lbl) for lbl in os.listdir(label_dir) if lbl.endswith('.txt')]
    images.sort()
    labels.sort()

    image_names = [os.path.splitext(os.path.basename(img))[0] for img in images]
    label_names = [os.path.splitext(os.path.basename(lbl))[0] for lbl in labels]
    paired_images = [img for img, img_name in zip(images, image_names) if img_name in label_names]
    paired_labels = [os.path.join(label_dir, f"{img_name}.txt") for img_name in image_names if img_name in label_names]
    print(f"Paired: {len(paired_images)} images, {len(paired_labels)} labels")

    # Filter valid PPE annotations
    ppe_class_ids = set(range(17))
    filtered_images = []
    filtered_labels = []
    for img_path, lbl_path in zip(paired_images, paired_labels):
        with open(lbl_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            bboxes = [line.split() for line in lines]
            valid_bboxes = [box for box in bboxes if len(box) >= 5]
            if valid_bboxes and any(int(box[0]) in ppe_class_ids for box in valid_bboxes):
                filtered_images.append(img_path)
                filtered_labels.append(lbl_path)

    print(f"Filtered: {len(filtered_images)} images, {len(filtered_labels)} labels")
    return filtered_images, filtered_labels

# If run directly, execute the function and store results as global variables
if __name__ == "__main__":
    filtered_images, filtered_labels = get_filtered_data()
else:
    # For backward compatibility when imported
    filtered_images, filtered_labels = get_filtered_data()
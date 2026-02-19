import os
import random
from PIL import Image, ImageEnhance

# ============================================
# CONFIGURATION - FAST DATASET
# ============================================
base_path = r"C:\Projects\DL\all images"
output_base = r"C:\Projects\DL\yolo_dataset_fast"

# REDUCED DATASET SIZES (for faster training)
num_train_images = 5000
num_val_images = 1000
num_test_images = 500

# Grid configuration (6-9 objects)
canvas_size = (640, 640)
grid_sizes = [(2, 3), (3, 3)]  # 2x3=6 or 3x3=9 objects

# ============================================
# CREATE DIRECTORY STRUCTURE
# ============================================
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(output_base, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(output_base, 'labels', split), exist_ok=True)

# ============================================
# HELPER FUNCTIONS
# ============================================
def get_images_by_class(base_path):
    """Returns dict: {class_name: [list of image paths]}"""
    class_images = {}
    
    for class_folder in os.listdir(base_path):
        folder_path = os.path.join(base_path, class_folder)
        if os.path.isdir(folder_path):
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
            images = [
                os.path.join(folder_path, f) 
                for f in os.listdir(folder_path) 
                if os.path.splitext(f)[1].lower() in image_extensions
            ]
            if images:
                class_images[class_folder] = images
    
    return class_images

def augment_image(img):
    """Apply random augmentations"""
    # Random rotation
    angle = random.randint(-15, 15)
    img = img.rotate(angle, expand=False, fillcolor=(255, 255, 255))
    
    # Random brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))
    
    # Random contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))
    
    # Random flip
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    
    return img

def generate_grid_image(class_images, class_to_id, output_image_path, output_label_path):
    """Generate grid-structured image with 6-9 objects"""
    
    # Random background color
    bg_color = tuple(random.randint(200, 255) for _ in range(3))
    canvas = Image.new('RGB', canvas_size, bg_color)
    
    # Choose random grid size (2x3=6 or 3x3=9)
    rows, cols = random.choice(grid_sizes)
    num_objects = rows * cols
    
    # Calculate cell size and padding
    cell_width = canvas_size[0] // cols
    cell_height = canvas_size[1] // rows
    padding = 10
    
    annotations = []
    
    # Select random classes for this grid
    selected_classes = random.sample(list(class_images.keys()), min(num_objects, len(class_images)))
    
    for idx in range(num_objects):
        # Get grid position
        row = idx // cols
        col = idx % cols
        
        # Select class (reuse if needed)
        class_name = selected_classes[idx % len(selected_classes)]
        image_path = random.choice(class_images[class_name])
        class_id = class_to_id[class_name]
        
        try:
            # Load object image
            obj_img = Image.open(image_path).convert('RGBA')
            
            # Resize to fit cell
            max_size = min(cell_width, cell_height) - (2 * padding)
            obj_img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Apply augmentations
            obj_img = augment_image(obj_img)
            
            # Calculate position (center in cell with random offset)
            cell_center_x = col * cell_width + cell_width // 2
            cell_center_y = row * cell_height + cell_height // 2
            
            # Add small random offset
            offset_x = random.randint(-20, 20)
            offset_y = random.randint(-20, 20)
            
            x = cell_center_x - obj_img.width // 2 + offset_x
            y = cell_center_y - obj_img.height // 2 + offset_y
            
            # Ensure within bounds
            x = max(0, min(x, canvas_size[0] - obj_img.width))
            y = max(0, min(y, canvas_size[1] - obj_img.height))
            
            # Paste object
            canvas.paste(obj_img, (x, y), obj_img if obj_img.mode == 'RGBA' else None)
            
            # Calculate bounding box
            x1, y1 = x, y
            x2, y2 = x + obj_img.width, y + obj_img.height
            
            # Convert to YOLO format (normalized)
            x_center = (x1 + x2) / 2 / canvas_size[0]
            y_center = (y1 + y2) / 2 / canvas_size[1]
            width = (x2 - x1) / canvas_size[0]
            height = (y2 - y1) / canvas_size[1]
            
            annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    # Save image
    canvas.save(output_image_path, 'JPEG', quality=95)
    
    # Save labels
    with open(output_label_path, 'w') as f:
        f.write('\n'.join(annotations))
    
    return len(annotations)

# ============================================
# MAIN EXECUTION
# ============================================
print("=" * 70)
print("YOLO FAST Dataset Generator - 6,500 Images (6-9 objects per image)")
print("=" * 70)

print("\nScanning for object classes...")
class_images = get_images_by_class(base_path)
class_names = sorted(class_images.keys())
class_to_id = {name: idx for idx, name in enumerate(class_names)}

print(f"\nFound {len(class_names)} object classes:")
print("-" * 70)
for name, idx in class_to_id.items():
    print(f"  Class {idx:2d}: {name:30s} ({len(class_images[name]):4d} images)")
print("-" * 70)

if len(class_names) != 39:
    print(f"\n⚠️  Warning: Expected 39 classes but found {len(class_names)}")
    print("This is okay, the code will work with any number of classes.")

# Create data.yaml
data_yaml = f"""path: {output_base}
train: images/train
val: images/val
test: images/test

nc: {len(class_names)}
names: {class_names}
"""

with open(os.path.join(output_base, 'data.yaml'), 'w') as f:
    f.write(data_yaml)

print(f"\n✅ Created data.yaml with {len(class_names)} classes")

print("\n" + "=" * 70)
print("Starting FAST dataset generation...")
print("=" * 70)

# ============================================
# GENERATE TRAINING SET
# ============================================
print(f"\nGenerating {num_train_images} training images...")
print("-" * 70)
for i in range(num_train_images):
    img_path = os.path.join(output_base, 'images', 'train', f'train_{i:05d}.jpg')
    label_path = os.path.join(output_base, 'labels', 'train', f'train_{i:05d}.txt')
    
    num_objs = generate_grid_image(class_images, class_to_id, img_path, label_path)
    
    if (i + 1) % 500 == 0:
        print(f"  Progress: {i+1:4d}/{num_train_images} ({num_objs} objects in last image)")

# ============================================
# GENERATE VALIDATION SET
# ============================================
print(f"\nGenerating {num_val_images} validation images...")
print("-" * 70)
for i in range(num_val_images):
    img_path = os.path.join(output_base, 'images', 'val', f'val_{i:05d}.jpg')
    label_path = os.path.join(output_base, 'labels', 'val', f'val_{i:05d}.txt')
    
    generate_grid_image(class_images, class_to_id, img_path, label_path)
    
    if (i + 1) % 200 == 0:
        print(f"  Progress: {i+1:4d}/{num_val_images}")

# ============================================
# GENERATE TEST SET
# ============================================
print(f"\nGenerating {num_test_images} test images...")
print("-" * 70)
for i in range(num_test_images):
    img_path = os.path.join(output_base, 'images', 'test', f'test_{i:05d}.jpg')
    label_path = os.path.join(output_base, 'labels', 'test', f'test_{i:05d}.txt')
    
    generate_grid_image(class_images, class_to_id, img_path, label_path)
    
    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1:4d}/{num_test_images}")

# ============================================
# SUMMARY
# ============================================
total_images = num_train_images + num_val_images + num_test_images

print("\n" + "=" * 70)
print("✅ FAST Dataset generation complete!")
print("=" * 70)
print(f"\nDataset saved to: {output_base}")
print(f"\nDataset statistics:")
print(f"  Total images:     {total_images:,}")
print(f"  Training set:     {num_train_images:,} ({num_train_images/total_images*100:.1f}%)")
print(f"  Validation set:   {num_val_images:,} ({num_val_images/total_images*100:.1f}%)")
print(f"  Test set:         {num_test_images:,} ({num_test_images/total_images*100:.1f}%)")
print(f"\nClasses:          {len(class_names)}")
print(f"Objects per image: 6-9 (grid structure)")
print(f"\nExpected training time on Colab GPU: ~30-45 minutes")
print(f"\nNext steps:")
print(f"  1. Upload '{output_base}' folder to Google Drive")
print(f"  2. Run the fast training script on Colab")
print("=" * 70)
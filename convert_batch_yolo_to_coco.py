"""
Batch YOLO to COCO Converter - Multiple Zip Files
Extracts all zip files in annotations folder, combines data, and converts to COCO format.
"""

import os
import json
import shutil
import glob
from pathlib import Path
from datetime import datetime
from PIL import Image
import numpy as np
from typing import List, Tuple, Dict
import zipfile
import argparse


class BatchYOLOToCOCOConverter:
    def __init__(self, source_dir: str = "./annotations", output_dir: str = "./dataset", 
                 train_split: float = 0.7, val_split: float = 0.15):
        """
        Initialize batch converter.
        
        Args:
            source_dir: Directory containing all zip files
            output_dir: Output directory for COCO format dataset
            train_split: Fraction of data for training (default 0.7)
            val_split: Fraction of data for validation (default 0.15, test gets remainder)
        """
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = 1 - train_split - val_split
        
        # Temporary extraction directory
        self.temp_dir = ".batch_yolo_temp"
        
        # Track all data
        self.all_images = []
        self.all_labels = []
        
        # Class mapping
        self.classes = {"room": 0}
        
    def find_zip_files(self) -> List[str]:
        """Find all zip files in source directory."""
        zip_files = glob.glob(os.path.join(self.source_dir, "*.zip"))
        zip_files.sort()
        
        if not zip_files:
            print(f"Error: No zip files found in {self.source_dir}")
            return []
        
        print(f"Found {len(zip_files)} zip files:")
        for i, zf in enumerate(zip_files, 1):
            print(f"  {i}. {Path(zf).name}")
        
        return zip_files
    
    def extract_all_zips(self, zip_files: List[str]) -> None:
        """Extract all zip files to temporary directory."""
        print(f"\nExtracting {len(zip_files)} zip files...")
        
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        os.makedirs(self.temp_dir, exist_ok=True)
        
        for i, zip_path in enumerate(zip_files, 1):
            zip_name = Path(zip_path).name
            print(f"  [{i}/{len(zip_files)}] Extracting {zip_name}...")
            
            try:
                extract_subdir = os.path.join(self.temp_dir, f"batch_{i}")
                os.makedirs(extract_subdir, exist_ok=True)
                
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_subdir)
                
                print(f"      ✓ Extracted to batch_{i}")
            except Exception as e:
                print(f"      ✗ Error extracting: {e}")
        
        print("Extraction complete!")
    
    def collect_all_data(self) -> Tuple[List[str], List[str]]:
        """Collect all images and labels from extracted batches."""
        print("\nCollecting all data from batches...")
        
        all_images = []
        all_labels = []
        
        # Find all batch directories
        batch_dirs = sorted(glob.glob(os.path.join(self.temp_dir, "batch_*")))
        
        for batch_dir in batch_dirs:
            batch_name = Path(batch_dir).name
            
            # Look for images and labels in this batch
            images_dir = os.path.join(batch_dir, "images")
            labels_dir = os.path.join(batch_dir, "labels")
            
            # If images/labels are directly in batch root (flattened structure)
            if not os.path.exists(images_dir):
                images_dir = batch_dir
            if not os.path.exists(labels_dir):
                labels_dir = batch_dir
            
            # Collect images
            if os.path.exists(images_dir):
                image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
                batch_images = [f for f in os.listdir(images_dir) 
                               if os.path.splitext(f)[1] in image_extensions]
                
                for img in batch_images:
                    src = os.path.join(images_dir, img)
                    all_images.append(src)
                
                print(f"  {batch_name}: {len(batch_images)} images")
            
            # Collect labels
            if os.path.exists(labels_dir):
                batch_labels = [f for f in os.listdir(labels_dir) 
                               if f.endswith('.txt')]
                
                for lbl in batch_labels:
                    src = os.path.join(labels_dir, lbl)
                    all_labels.append(src)
        
        print(f"\nTotal collected: {len(all_images)} images, {len(all_labels)} labels")
        return all_images, all_labels
    
    def read_yolo_polygons(self, label_file: str) -> List[Dict]:
        """Read YOLO format polygon annotations from .txt file."""
        polygons = []
        
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    class_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    
                    if len(coords) < 6:  # At least 3 points
                        continue
                    
                    polygons.append({
                        "class_id": class_id,
                        "coords": coords
                    })
        except Exception as e:
            print(f"  Error reading {label_file}: {e}")
        
        return polygons
    
    def get_bbox_from_polygon(self, coords: List[float], img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """Get bounding box from normalized polygon coordinates."""
        x_coords = [coords[i] * img_width for i in range(0, len(coords), 2)]
        y_coords = [coords[i] * img_height for i in range(1, len(coords), 2)]
        
        x_min = min(x_coords)
        x_max = max(x_coords)
        y_min = min(y_coords)
        y_max = max(y_coords)
        
        return [x_min, y_min, x_max - x_min, y_max - y_min]
    
    def process_image(self, image_path: str, label_path: str, image_id: int, annotation_id: int, coco_split: dict) -> Tuple[int, int, dict]:
        """Process single image and update COCO split data."""
        try:
            img = Image.open(image_path)
            img_width, img_height = img.size
            
            image_info = {
                "id": image_id,
                "file_name": Path(image_path).name,
                "width": img_width,
                "height": img_height
            }
            coco_split["images"].append(image_info)
            
            if os.path.exists(label_path):
                polygons = self.read_yolo_polygons(label_path)
                
                for polygon in polygons:
                    class_id = polygon["class_id"]
                    coords = polygon["coords"]
                    
                    bbox = self.get_bbox_from_polygon(coords, img_width, img_height)
                    segmentation = [coords]
                    area = bbox[2] * bbox[3]
                    
                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id,
                        "bbox": bbox,
                        "area": area,
                        "segmentation": segmentation,
                        "iscrowd": 0
                    }
                    coco_split["annotations"].append(annotation)
                    annotation_id += 1
            
            return image_id + 1, annotation_id, coco_split
            
        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            return image_id, annotation_id, coco_split
    
    def save_split(self, split_name: str, coco_data: dict) -> None:
        """Save COCO annotations for a split."""
        split_dir = os.path.join(self.output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        
        if not coco_data.get("categories"):
            coco_data["categories"] = [
                {
                    "id": 0,
                    "name": "room",
                    "supercategory": "object"
                }
            ]
        
        annotations_path = os.path.join(split_dir, "_annotations.coco.json")
        with open(annotations_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"  Saved: {split_name}/_annotations.coco.json")
        print(f"    - Images: {len(coco_data['images'])}")
        print(f"    - Annotations: {len(coco_data['annotations'])}")
    
    def convert(self):
        """Main batch conversion pipeline."""
        print("=" * 70)
        print("Batch YOLO to COCO Conversion")
        print("=" * 70)
        
        # Step 1: Find zip files
        zip_files = self.find_zip_files()
        if not zip_files:
            return False
        
        # Step 2: Extract all zips
        self.extract_all_zips(zip_files)
        
        # Step 3: Collect all data
        all_image_paths, all_label_paths = self.collect_all_data()
        
        if not all_image_paths:
            print("Error: No images found after extraction!")
            return False
        
        # Step 4: Create image->label mapping
        label_map = {}
        for label_path in all_label_paths:
            label_name = Path(label_path).stem
            label_map[label_name] = label_path
        
        # Step 5: Split dataset
        total_images = len(all_image_paths)
        n_train = int(total_images * self.train_split)
        n_val = int(total_images * self.val_split)
        
        splits = {
            'train': all_image_paths[:n_train],
            'valid': all_image_paths[n_train:n_train + n_val],
            'test': all_image_paths[n_train + n_val:]
        }
        
        print(f"\nDataset split:")
        print(f"  Train: {len(splits['train'])} images ({self.train_split*100:.0f}%)")
        print(f"  Valid: {len(splits['valid'])} images ({self.val_split*100:.0f}%)")
        print(f"  Test:  {len(splits['test'])} images ({self.test_split*100:.0f}%)")
        
        # Step 6: Process each split
        print("\nProcessing splits...")
        for split_name, image_paths in splits.items():
            print(f"\n{split_name.upper()}:")
            
            coco_split = {
                "info": {
                    "description": "Batch converted from YOLO Segmentation format",
                    "version": "1.0",
                    "year": datetime.now().year,
                    "date_created": datetime.now().isoformat()
                },
                "licenses": [],
                "images": [],
                "annotations": []
            }
            
            image_id = 1
            annotation_id = 1
            processed = 0
            
            for image_path in image_paths:
                image_name = Path(image_path).stem
                label_path = label_map.get(image_name, None)
                
                image_id, annotation_id, coco_split = self.process_image(
                    image_path, label_path, image_id, annotation_id, coco_split
                )
                processed += 1
            
            # Save split
            self.save_split(split_name, coco_split)
        
        # Step 7: Copy images to output directory
        print("\nCopying images to output directory...")
        for split_name, image_paths in splits.items():
            split_dir = os.path.join(self.output_dir, split_name)
            
            for image_path in image_paths:
                dst = os.path.join(split_dir, Path(image_path).name)
                if not os.path.exists(dst):
                    shutil.copy2(image_path, dst)
        
        print("  ✓ Images copied")
        
        # Step 8: Cleanup
        print(f"\nCleaning up temporary files...")
        shutil.rmtree(self.temp_dir)
        
        print("\n" + "=" * 70)
        print("✓ Batch Conversion Complete!")
        print(f"Output directory: {self.output_dir}")
        print("=" * 70)
        
        return True


def main():
    parser = argparse.ArgumentParser(description="Batch convert YOLO format to COCO format")
    parser.add_argument("--source", type=str, default="./annotations",
                       help="Directory containing zip files (default: ./annotations)")
    parser.add_argument("--output", type=str, default="./dataset",
                       help="Output directory for COCO format dataset")
    parser.add_argument("--train-split", type=float, default=0.7,
                       help="Fraction of data for training")
    parser.add_argument("--val-split", type=float, default=0.15,
                       help="Fraction of data for validation")
    
    args = parser.parse_args()
    
    # Verify source directory exists
    if not os.path.exists(args.source):
        print(f"Error: Source directory not found: {args.source}")
        return 1
    
    # Create converter and run
    converter = BatchYOLOToCOCOConverter(
        source_dir=args.source,
        output_dir=args.output,
        train_split=args.train_split,
        val_split=args.val_split
    )
    
    success = converter.convert()
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())

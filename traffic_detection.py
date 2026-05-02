import cv2
import numpy as np
import json
import pandas as pd 
import os 
def detect_traffic_signs(full_image_bgr, min_area=400, max_aspect_ratio=1.5):
    hsv = cv2.cvtColor(full_image_bgr, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    
    # Create masks and combine them
    mask_r1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_r2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_b  = cv2.inRange(hsv, lower_blue, upper_blue)
    
    mask = cv2.bitwise_or(mask_r1, mask_r2)
    mask = cv2.bitwise_or(mask, mask_b)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = max(w, h) / min(w, h)
        
        # Filter by geometry
        if aspect_ratio <= max_aspect_ratio:
            margin = int(0.1 * max(w, h))
            H, W = full_image_bgr.shape[:2]
            
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(W, x + w + margin)
            y2 = min(H, y + h + margin)
            
            cropped_sign = full_image_bgr[y1:y2, x1:x2]
            
            detections.append({
                "crop": cropped_sign,
                "bbox": (x1, y1, x2, y2)
            })
            
    return detections


DETECTOR_PARAMS = {
    "lower_red1": [0, 70, 50],   "upper_red1": [10, 255, 255],
    "lower_red2": [160, 70, 50], "upper_red2": [180, 255, 255],
    "lower_blue": [90, 50, 50],  "upper_blue": [130, 255, 255],
    "min_area": 400,
    "max_aspect_ratio": 1.5,
    "padding_margin_pct": 0.1
}

def save_detector(filepath="detector_config.json"):
    with open(filepath, "w") as f:
        json.dump(DETECTOR_PARAMS, f, indent=4)
    print(f"  Saved detector configuration → {filepath}")

def load_detector(filepath="detector_config.json"):
    with open(filepath, "r") as f:
        return json.load(f)


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def evaluate_detection(csv_path, dataset_root, iou_threshold=0.5):
    """
    Runs the detector over the test set to calculate Precision, Recall, and F1.
    """
    print(f"\nEvaluating Detector Metrics (IoU threshold: {iou_threshold})...")
    df = pd.read_csv(csv_path)
    
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    ious = []

    n = len(df)
    for idx, row in df.iterrows():
        if (idx+1) % 500 == 0 or idx == n-1:
            print(f"  Processed {idx+1}/{n} images", end="\r")
            
        rel_path = str(row["Path"]).strip().replace("\\", "/")
        img_path = os.path.join(dataset_root, rel_path)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        gt_box = (int(row["Roi.X1"]), int(row["Roi.Y1"]), int(row["Roi.X2"]), int(row["Roi.Y2"]))
        
        detections = detect_traffic_signs(img) # Uses the function from our previous conversation
        pred_boxes = [det["bbox"] for det in detections]
        
        matched_gt = False
        
        if not pred_boxes:
            false_negatives += 1
            continue
        best_iou = 0
        for p_box in pred_boxes:
            iou = compute_iou(gt_box, p_box)
            if iou > best_iou:
                best_iou = iou
                
        if best_iou >= iou_threshold:
            true_positives += 1
            ious.append(best_iou)
            false_positives += (len(pred_boxes) - 1)
        else:
            false_negatives += 1               # Missed the actual sign
            false_positives += len(pred_boxes) # Everything we found was wrong

    print() # Clear line
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    mean_iou = np.mean(ious) if ious else 0

    print(f"{'═'*40}")
    print("  Detection Metrics")
    print(f"{'═'*40}")
    print(f"  Total Images    : {n}")
    print(f"  Mean IoU (TPs)  : {mean_iou:.4f}")
    print(f"  Precision       : {precision:.4f}  (How accurate are our detections?)")
    print(f"  Recall          : {recall:.4f}  (How many total signs did we find?)")
    print(f"  F1-Score        : {f1_score:.4f}")
    print(f"{'═'*40}\n")
    
    return precision, recall, f1_score, mean_iou


if __name__ == "__main__":
    # 1. Define your dataset paths
    # (Using the path from your original classification script)
    DATASET_ROOT = "/home/mo/faculty_study/4.2-grade/computer_vision/v4_traffic_sign/GTSRB"
    TEST_CSV_PATH = os.path.join(DATASET_ROOT, "Test.csv")

    print("\n" + "═"*58)
    print("  Standalone Traffic Sign Detector")
    print("═"*58)

    # 2. Save the detector configuration
    print("\n[1/2] Saving detector configuration...")
    save_detector("detector_config.json")

    # 3. Evaluate the detector using the Test dataset
    print("\n[2/2] Starting evaluation...")
    if os.path.exists(TEST_CSV_PATH):
        evaluate_detection(TEST_CSV_PATH, DATASET_ROOT, iou_threshold=0.5)
    else:
        print(f"Error: Could not find Test.csv at {TEST_CSV_PATH}")
        print("Please check your DATASET_ROOT path.")
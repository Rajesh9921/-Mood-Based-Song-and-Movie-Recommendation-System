# Signature-Verification-ML

# A machine learning-based system for offline signature verification using image processing and deep learning. Detects forged signatures with accuracy.
import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

# 1. Preprocess Image Function
def preprocess(image_path):
    img = cv2.imread(image_path, 0)  # Read grayscale
    img = cv2.resize(img, (200, 100))
    _, img = cv2.threshold(img, 120, 255, cv2.THRESH_BINARY)
    return img

# 2. Feature Extraction using ORB
def extract_features(img):
    orb = cv2.ORB_create()
    keypoints, descriptors = orb.detectAndCompute(img, None)
    if descriptors is None:
        return np.zeros((1, 32))  # If no features detected
    return descriptors.mean(axis=0).reshape(1, -1)  # Avg descriptor

# 3. Load Training Signatures
train_features = []
train_folder = "data/train/"

for file in os.listdir(train_folder):
    img = preprocess(train_folder + file)
    feat = extract_features(img)
    train_features.append(feat)

train_features = np.vstack(train_features)

# 4. Test New Signature
test_image = "data/test/test1.png"
test_img = preprocess(test_image)
test_feat = extract_features(test_img)

# 5. Calculate Similarity
scores = cosine_similarity(test_feat, train_features)
max_score = scores.max() * 100

print("🔹 Match Percentage:", round(max_score, 2), "%")

# 6. Decision
if max_score >= 40:
    print("✅ Signature Verified (Genuine)")
else:
    print("⚠ Fake or New Signature Detected")


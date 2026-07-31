import cv2
import numpy as np

print("====================================")
print(" Image Segmentation using OpenCV")
print("====================================")

# Read the original image
image = cv2.imread("input_image.jpg")

if image is None:
    print("Error: input_image.jpg not found!")
    exit()

# Read the ground truth mask
ground_truth = cv2.imread("ground_truth_mask.png", cv2.IMREAD_GRAYSCALE)

if ground_truth is None:
    print("Error: ground_truth_mask.png not found!")
    exit()

# Resize ground truth mask to match image size
ground_truth = cv2.resize(ground_truth, (image.shape[1], image.shape[0]))

# Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Create predicted mask using thresholding
_, predicted_mask = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)

# Save predicted mask
cv2.imwrite("predicted_mask.png", predicted_mask)

# Convert masks to binary (True/False)
ground_truth_binary = ground_truth > 0
predicted_binary = predicted_mask > 0

# Calculate Intersection
intersection = np.logical_and(ground_truth_binary, predicted_binary)

# Calculate Union
union = np.logical_or(ground_truth_binary, predicted_binary)

# Calculate IoU
iou = np.sum(intersection) / np.sum(union)

# Print results
print("Intersection Pixels :", np.sum(intersection))
print("Union Pixels        :", np.sum(union))
print("IoU Score           :", round(iou, 4))
print("IoU Percentage      :", round(iou * 100, 2), "%")

# Display images
cv2.imshow("Original Image", image)
cv2.imshow("Ground Truth Mask", ground_truth)
cv2.imshow("Predicted Mask", predicted_mask)

cv2.waitKey(0)
cv2.destroyAllWindows()
# TODO List for Image Detection Improvement

## Step 1: Download and Inspect Dataset
- [x] Download the Amazon Product Images Dataset using kagglehub.
- Inspect the dataset structure to confirm labels and format for training.

## Step 2: Prepare Dataset for Training
- [x] Process the dataset into a format suitable for fine-tuning DETR (e.g., COCO format if needed).
- [ ] Inspect the downloaded dataset structure to confirm labels and format for training.
- Filter or select images related to cherries/fruits if necessary.

## Step 3: Create Training Script
- [x] Create train_model.py to fine-tune DETR model on the dataset for object detection.

## Step 4: Update Detection Script
- [x] Modify classify_one.py to use object detection pipeline with the fine-tuned model.
- [x] Increase font size for annotations (e.g., to 40).
- [x] Annotate images with bounding boxes and labels.

## Step 5: Train the Model
- Run the training script to fine-tune the model.

## Step 6: Test and Verify
- Run the updated classify_one.py on cherry.jpg and cherry1.jpg.
- Verify correct detection and annotations.

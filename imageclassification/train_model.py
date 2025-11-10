import torch
from transformers import DetrImageProcessor, DetrForObjectDetection
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tqdm import tqdm

class CustomDataset(Dataset):
    def __init__(self, processor, categories):
        self.dataset = load_dataset("coco", "2017", split="train")
        self.processor = processor
        self.categories = categories
        # Get category ids
        cat_info = self.dataset.features['objects'].feature['category'].names
        self.cat_ids = [i for i, name in enumerate(cat_info) if name in categories]
        # Filter the dataset
        self.filtered_dataset = self.dataset.filter(lambda example: any(cat in self.cat_ids for cat in example['objects']['category']))

    def __len__(self):
        return len(self.filtered_dataset)

    def __getitem__(self, idx):
        example = self.filtered_dataset[idx]
        image = example['image']
        objects = example['objects']
        bboxes = objects['bbox']
        labels = objects['category']
        # Filter to electronic
        filtered_bboxes = []
        filtered_labels = []
        for b, l in zip(bboxes, labels):
            if l in self.cat_ids:
                filtered_bboxes.append(b)
                filtered_labels.append(l)
        # Process
        inputs = self.processor(images=image, annotations=[{"bbox": filtered_bboxes, "category_id": filtered_labels}], return_tensors="pt")
        return inputs

def train_model(output_dir="./fine_tuned_detr"):
    # Load processor and model
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    # Electronic categories
    categories = ['laptop', 'mouse', 'keyboard', 'cell phone', 'remote', 'tv', 'microwave', 'oven', 'toaster', 'blender', 'refrigerator']

    # Create dataset and dataloader
    dataset = CustomDataset(processor, categories)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Training loop (simplified, reduce epochs for demo)
    num_epochs = 2  # Reduced for quick training
    for epoch in range(num_epochs):
        epoch_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            pixel_values = batch["pixel_values"].to(device)
            labels = [{k: v.to(device) for k, v in label.items()} for label in batch["labels"]]

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {epoch_loss / len(dataloader)}")

    # Save the model
    import os
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    train_model()

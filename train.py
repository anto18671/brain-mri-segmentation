from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection import MaskRCNN
from torchvision.ops import FeaturePyramidNetwork
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2
from torch.optim import AdamW
from timm import create_model
from itertools import count
import torch.nn as nn
from tqdm import tqdm
import random
import torch
import math
import cv2
import os

# Import albumentations for augmentation
from albumentations import (
    ToGray, OpticalDistortion, RandomGamma,
    Compose, HorizontalFlip, VerticalFlip, MotionBlur,
    ColorJitter, Affine, ToFloat
)

# Supported image extensions
image_extensions = ['*.png', '*.jpg', '*.jpeg']

# Define constants for input sizes
INPUT_HEIGHT, INPUT_WIDTH = 432, 768

# Custom dataset
class BrainDataset(Dataset):
    def __init__(self, data_list, transform):
        # Initialize transformations
        self.transform = transform

        # Store (image_path, mask_path) pairs
        self.data = data_list

        # Print dataset size
        print(f"[BrainDataset] Using {len(self.data)} image-mask pairs")

    # Dataset length
    def __len__(self):
        return len(self.data)

    # Get one sample
    def __getitem__(self, idx):
        # Unpack paths
        image_path, mask_path = self.data[idx]

        # Read image
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read mask
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # Apply transform (ignoring bboxes)
        transformed = self.transform(image=image, mask=mask)
        image = transformed["image"]
        mask = transformed["mask"]

        # Return image and mask
        return image, mask

# Creates a warmup and exponential scheduler with an optional cycling element
class WarmupExponentialLR:
# Initializes instance with optimizer, decay factor, warmup steps, cycle frequency, and cycle amplitude
    def __init__(self, optimizer, decay_factor, warmup_steps=0, cycle_frequency=1, cycle_amplitude=0.0):
        # Store the optimizer
        self.optimizer = optimizer

        # Store the warmup steps
        self.warmup_steps = warmup_steps

        # Store the decay factor
        self.decay_factor = decay_factor

        # Store the cycle frequency
        self.cycle_frequency = cycle_frequency

        # Store the cycle amplitude
        self.cycle_amplitude = cycle_amplitude

        # Create a step counter
        self.current_step_counter = count(1)

        # Loop over parameter groups in the optimizer
        for param_group in self.optimizer.param_groups:
            # Set initial_lr if not already present
            param_group.setdefault('initial_lr', param_group['lr'])

    # Updates the learning rate at each step
    def step(self):
        # Get the current step
        step = next(self.current_step_counter)

        # Compute the new learning rate
        lr = self.get_lr(step)

        # Loop over parameter groups in the optimizer
        for param_group in self.optimizer.param_groups:
            # Update the learning rate in the parameter group
            param_group['lr'] = lr

    # Computes the learning rate based on warmup, exponential decay, and cycling
    def get_lr(self, step):
        # Get the initial learning rate from the first parameter group
        initial_lr = self.optimizer.param_groups[0]['initial_lr']

        # Check if the current step is within warmup
        if step <= self.warmup_steps:
            # Compute progress fraction during warmup
            progress = step / self.warmup_steps

            # Compute a cosine-based schedule during warmup
            base_lr = initial_lr * 0.5 * (1 + math.cos(math.pi * (1 - progress)))
        else:
            # Determine how many steps have passed after warmup
            decay_steps = step - self.warmup_steps

            # Apply exponential decay after warmup
            base_lr = initial_lr * (self.decay_factor ** decay_steps)

        # Compute a sine-based cycling factor
        cycle_factor = 1 + self.cycle_amplitude * math.sin(2 * math.pi * step / self.cycle_frequency)

        # Return the final learning rate including the cycling component
        return base_lr * cycle_factor

# Define custom model class BrainModel
class BrainModel(nn.Module):
    # Initialize the BrainModel
    def __init__(self):
        # Call parent class initializer
        super().__init__()
        # Define a custom backbone class that keeps ablation logic
        class CustomBackbone(nn.Module):
            # Initialize the custom backbone
            def __init__(self, stage_indexes=[1, 2]):
                # Call parent class initializer
                super().__init__()
                # Create EfficientViT model with pretrained weights
                self.efficientvit = create_model(
                    'efficientvit_b2',
                    pretrained=True,
                    num_classes=2
                )

                # Remove the head
                self.remove_head()

                # Ablate the specified stages
                self.ablate_stage(3, [0, 1, 2, 3, 4, 5, 6])

                # Save stage indexes
                self.stage_indexes = stage_indexes
            
            # Remove head
            def remove_head(self):
                # Delete head
                del self.efficientvit.head
            
            # Ablate specific blocks
            def ablate_stage(self, stage_idx, block_indices):
                # Convert to list
                blocks = list(self.efficientvit.stages[stage_idx].blocks)

                # Print before ablation
                print(f"Stage {stage_idx} - Blocks before ablation: {len(blocks)}")

                # Iterate in reverse
                for index in sorted(block_indices, reverse=True):
                    # Delete block
                    del blocks[index]

                # Print after ablation
                print(f"Stage {stage_idx} - Blocks after ablation: {len(blocks)}")

                # If empty, delete entire stage
                if len(blocks) == 0:
                    del self.efficientvit.stages[stage_idx]
                else:
                    self.efficientvit.stages[stage_idx].blocks = nn.Sequential(*blocks)
            
            # Forward pass returning selected features
            def forward(self, x):
                # Apply stem
                x = self.efficientvit.stem(x)

                # Iterate stages sequentially and collect selected features
                features_list = [
                    x for idx, stage in enumerate(self.efficientvit.stages)
                    if (x := stage(x)) is not None and idx in self.stage_indexes
                ]

                # Return dictionary of features
                return {str(i): feat for i, feat in enumerate(features_list)}
        
        # Define a wrapper class to add FPN
        class BackboneWithFPN(nn.Module):
            # Initialize the BackboneWithFPN
            def __init__(self, backbone, return_layers, in_channels_list, out_channels):
                # Call parent
                super().__init__()
                # Save body
                self.body = backbone

                # Save return layers
                self.return_layers = return_layers

                # Create FPN
                self.fpn = FeaturePyramidNetwork(
                    in_channels_list=in_channels_list,
                    out_channels=out_channels
                )

                # Save out_channels
                self.out_channels = out_channels
            
            # Forward pass for the BackboneWithFPN
            def forward(self, x):
                # Get features
                features = self.body(x)

                # Return FPN features
                return self.fpn({k: features[k] for k in self.return_layers})
            
        # Instantiate the custom backbone with ablation logic
        backbone = CustomBackbone()

        # Create a list of input channels for the FPN
        IN_CHANNELS_LIST = [96, 192]
        RETURN_LAYERS = ['0', '1']

        # Wrap the custom backbone with the FPN to produce unified output features
        backbone_with_fpn = BackboneWithFPN(backbone, RETURN_LAYERS, IN_CHANNELS_LIST, out_channels=96)

        # Original boxes size
        ORIGINAL_BOXES_SIZE = [13, 19, 25]

        # Safe box size
        SAFE_BOX_SIZE = [val + 4 for val in ORIGINAL_BOXES_SIZE]

        # Anchors size
        ANCHORS_SIZE = (
            [val // 2 for val in SAFE_BOX_SIZE],
            [val // 1 for val in SAFE_BOX_SIZE],
        )

        # Print the anchor sizes
        print(f"Anchors size: {ANCHORS_SIZE}")

        # Define an anchor generator with sizes and aspect ratios matching the FPN maps
        anchor_generator = AnchorGenerator(
            sizes=ANCHORS_SIZE,
            aspect_ratios=([1.0], [1.0], [1.0]) * 2,
        )

        # Create Mask R-CNN
        self.model = MaskRCNN(
            backbone=backbone_with_fpn,
            num_classes=2,
            rpn_anchor_generator=anchor_generator,
            min_size=INPUT_HEIGHT,
            max_size=INPUT_WIDTH,
            box_detections_per_img=120,
            box_nms_thresh=0.2,
            box_score_thresh=0.275,
            rpn_nms_thresh=0.75
        )

        # Replace the box predictor for 2 classes
        in_features_box = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, 2)

        # Replace the mask predictor for 2 classes
        in_features_mask = self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, 2)

    # Print model parameters and count Conv and Linear layers
    def print_model_parameters(self):
        # Count Conv and Linear layers
        conv_count = sum(isinstance(m, nn.Conv2d) for m in self.modules())
        linear_count = sum(isinstance(m, nn.Linear) for m in self.modules())

        # Print model statistics
        print(f"Total Parameters: {sum(p.numel() for p in self.parameters())}")
        print(f"Trainable Parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")
        print(f"Conv Layers: {conv_count}, Linear Layers: {linear_count}")

    # Forward method specifically for training
    def forward_train(self, images, targets):
        # Return the model output for training
        return self.model(images, targets)

    # Forward for validation
    def forward(self, images):
        # Return the model output for inference
        return self.model(images)

# Define function to export model to ONNX format
def save_model_to_onnx(model, save_path):
    # Set model to evaluation mode
    model.eval()

    # Choose device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Create dummy input
    dummy_input = torch.rand(1, 3, INPUT_HEIGHT, INPUT_WIDTH, device=device)

    # Move model to device
    with torch.no_grad():
        outputs = model(dummy_input)

    # Print model outputs
    print(outputs[0].keys())

    # Export to ONNX
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            save_path,
            opset_version=13,
            training=torch.onnx.TrainingMode.EVAL,
            input_names=['input'],
            output_names=['boxes', 'labels', 'scores'],
        )

    # Print path to ONNX model
    print(f"Model exported to ONNX format at {save_path}")

# Load and split the data
def load_and_split_data(use_validation=True, train_ratio=0.9):
    # Define the dataset root path
    ROOT_PATH = 'kaggle_3m/'

    # Collect all images while avoiding the 'old' folder
    image_paths = [
        os.path.join(dirpath, fname)
        for dirpath, _, filenames in os.walk(ROOT_PATH)
        for fname in filenames
        if fname.lower().endswith('.tif') and not fname.lower().endswith('_mask.tif')
    ]

    # Filter out images without a corresponding mask
    data = [
        (img, os.path.splitext(img)[0] + "_mask.tif")
        for img in image_paths
        if os.path.exists(os.path.splitext(img)[0] + "_mask.tif")
    ]

    # Set the random seed
    random.seed(42)

    # Ensure each pair is unique and count correctly
    unique_data = list({pair for pair in data})

    # Shuffle the data
    random.shuffle(unique_data)

    # Initialize training and validation data
    train_data, val_data = [], []

    # Split the dataset
    split_index = int(len(unique_data) * train_ratio) if use_validation else len(unique_data)

    # Training data split
    train_data = unique_data[:split_index]

    # Validation data split
    val_data = unique_data[split_index:]

    # Print some statistics
    print(f"Total images: {len(unique_data)}")
    print(f"Training images: {len(train_data)}")
    print(f"Validation images: {len(val_data)}")

    # Training transformations
    train_transform = Compose([
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.5),
        ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.02,
            p=1.0,
        ),
        RandomGamma(
            gamma_limit=(95, 105),
            p=1.0,
        ),
        MotionBlur(
            blur_limit=(3, 11),
            allow_shifted=True,
            p=0.275,
        ),
        OpticalDistortion(
            distort_limit=(-0.2, 0.2),
            p=0.75,
        ),
        Affine(
            translate_percent=(0.0, 0.15),
            scale=(0.9, 1.1),
            rotate=(-20.0, 20.0),
            p=1.0,
        ),
        ToGray(p=0.1),
        ToFloat(max_value=255.0),
        ToTensorV2(),
    ])

    # Validation transformations
    valid_transform = Compose([
        ToFloat(max_value=255.0),
        ToTensorV2(),
    ])

    # Initialize train dataset
    train_dataset = BrainDataset(
        train_data,
        train_transform,
    )

    # Initialize validation dataset
    val_dataset = BrainDataset(
        val_data,
        valid_transform,
    ) if use_validation else None

    # Initialize data loaders for training
    train_loader = DataLoader(
        train_dataset,
        batch_size=6,
        shuffle=True,
        drop_last=True,
        num_workers=6,
        collate_fn=collate_fn,
        persistent_workers=True,
    )

    # Initialize data loaders for validation
    val_loader = DataLoader(
        val_dataset,
        batch_size=6,
        shuffle=False,
        drop_last=True,
        num_workers=2,
        collate_fn=collate_fn,
        persistent_workers=True,
    ) if use_validation else None

    # Return the training and validation data
    return train_loader, val_loader

# Define the collate function
def collate_fn(batch):
    return tuple(zip(*batch))

# Main function
def main():
    # Backend configuration
    torch.backends.cudnn.benchmark = True

    # Load and split the data
    train_loader, val_loader = load_and_split_data()

    # Move to GPU if available
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Instantiate the model
    model = BrainModel().to(device)

    # Print the model
    print(model)

    # Print model parameters
    model.print_model_parameters()

    # Define number of epochs
    EPOCHS = 20

    # Initialize the optimizer
    optimizer = AdamW(model.parameters(), lr=7.25e-5, weight_decay=1e-2)

    # Compute decay factor per step
    decay_factor = 0.9625 ** (1 / len(train_loader))

    # Initialize LR scheduler
    scheduler = WarmupExponentialLR(
        optimizer,
        decay_factor=decay_factor,
        warmup_steps=128,
        cycle_frequency=128,
        cycle_amplitude=0.0
    )

    # Training loop with optional validation
    for epoch in range(1, EPOCHS + 1):
        # Initialize running training loss
        running_train_loss = 0.0

        # Set model to training mode
        model.train()

        # Zero optimizer gradients
        optimizer.zero_grad()

        # Create training progress bar
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]", unit="step")

        # Iterate over training batches
        for batch_idx, (images, masks) in enumerate(progress_bar, start=1):
            # Move images to device
            images = [img.to(device) for img in images]

            # Initialize per-batch targets
            targets = []
            valid_indices = []

            # Build per-image targets from masks
            for i, mask_tensor in enumerate(masks):
                # Convert mask to numpy on CPU
                m = mask_tensor.detach().cpu().numpy()

                # Ensure single-channel 2D
                if m.ndim == 3:
                    m = m.squeeze(0)

                # Binarize mask
                m = (m > 0.5).astype('uint8')

                # Find connected components
                num_labels, labels = cv2.connectedComponents(m)

                # Initialize instance collections
                inst_masks = []
                boxes = []

                # Convert components into instances
                for lbl in range(1, num_labels):
                    # Build instance mask
                    inst = (labels == lbl).astype('uint8')

                    # Skip tiny regions
                    if inst.sum() < 8:
                        continue

                    # Compute bounding box
                    ys, xs = inst.nonzero()
                    x1 = float(xs.min())
                    y1 = float(ys.min())
                    x2 = float(xs.max() + 1)
                    y2 = float(ys.max() + 1)

                    # Append instance data
                    inst_masks.append(torch.as_tensor(inst, dtype=torch.uint8))
                    boxes.append([x1, y1, x2, y2])

                # Keep only images with at least one instance
                if len(inst_masks) > 0:
                    # Build target dict for Mask R-CNN
                    target = {
                        'boxes': torch.as_tensor(boxes, dtype=torch.float32, device=device),
                        'labels': torch.ones((len(boxes),), dtype=torch.int64, device=device),
                        'masks': torch.stack(inst_masks).to(device)
                    }

                    # Append target and index
                    targets.append(target)
                    valid_indices.append(i)

            # Skip if no valid targets
            if len(targets) == 0:
                continue

            # Align images and targets
            images_valid = [images[i] for i in valid_indices]

            # Forward pass to obtain model loss dict
            loss_dict = model.forward_train(images_valid, targets)

            # Sum all model losses (classification, box, mask, RPN)
            losses = sum(loss for loss in loss_dict.values())

            # Backpropagate model loss
            losses.backward()

            # Optimizer step
            optimizer.step()

            # Zero gradients
            optimizer.zero_grad()

            # Scheduler step
            scheduler.step()

            # Update running loss
            running_train_loss += float(losses.detach().item())

            # Compute average loss
            avg_loss = running_train_loss / batch_idx

            # Update progress bar
            progress_bar.set_postfix(
                avg_loss=f"{avg_loss:.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        # Close training progress bar
        progress_bar.close()

        # Compute epoch training loss
        avg_train_loss = running_train_loss / max(1, len(train_loader))

        # Print epoch training loss
        print(f"Epoch [{epoch}/{EPOCHS}] Training Loss: {avg_train_loss:.6f}")

        # Perform validation if enabled
        if val_loader:
            # Initialize running validation loss
            running_val_loss = 0.0

            # Disable gradients during validation
            with torch.no_grad():
                # Create validation progress bar
                val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Valid]", unit="batch")

                # Iterate over validation batches
                for batch_idx, (images, masks) in enumerate(val_bar, start=1):
                    # Move images to device
                    images = [img.to(device) for img in images]

                    # Initialize targets for validation
                    targets = []
                    valid_indices = []

                    # Build targets from masks
                    for i, mask_tensor in enumerate(masks):
                        # Convert mask to numpy on CPU
                        m = mask_tensor.detach().cpu().numpy()

                        # Ensure single-channel 2D
                        if m.ndim == 3:
                            m = m.squeeze(0)

                        # Binarize mask
                        m = (m > 0.5).astype('uint8')

                        # Find connected components
                        num_labels, labels = cv2.connectedComponents(m)

                        # Initialize instance collections
                        inst_masks = []
                        boxes = []

                        # Convert components into instances
                        for lbl in range(1, num_labels):
                            # Build instance mask
                            inst = (labels == lbl).astype('uint8')

                            # Skip tiny regions
                            if inst.sum() < 8:
                                continue

                            # Compute bounding box
                            ys, xs = inst.nonzero()
                            x1 = float(xs.min())
                            y1 = float(ys.min())
                            x2 = float(xs.max() + 1)
                            y2 = float(ys.max() + 1)

                            # Append instance data
                            inst_masks.append(torch.as_tensor(inst, dtype=torch.uint8))
                            boxes.append([x1, y1, x2, y2])

                        # Keep only images with at least one instance
                        if len(inst_masks) > 0:
                            # Build target dict for Mask R-CNN
                            target = {
                                'boxes': torch.as_tensor(boxes, dtype=torch.float32, device=device),
                                'labels': torch.ones((len(boxes),), dtype=torch.int64, device=device),
                                'masks': torch.stack(inst_masks).to(device)
                            }

                            # Append target and index
                            targets.append(target)
                            valid_indices.append(i)

                    # Skip if no valid targets
                    if len(targets) == 0:
                        continue

                    # Align images and targets
                    images_valid = [images[i] for i in valid_indices]

                    # Forward pass to obtain model loss dict on validation
                    loss_dict = model.forward_train(images_valid, targets)

                    # Sum all model losses
                    losses = sum(loss for loss in loss_dict.values())

                    # Accumulate validation loss
                    running_val_loss += float(losses.detach().item())

                    # Compute average validation loss
                    avg_val_loss = running_val_loss / batch_idx

                    # Update validation progress bar
                    val_bar.set_postfix(val_loss=f"{avg_val_loss:.3f}")

                # Close validation progress bar
                val_bar.close()

            # Clear validation loss
            model.eval()

            # Compute epoch validation loss
            avg_val_loss = running_val_loss / max(1, len(val_loader))

            # Print epoch validation loss
            print(f"Epoch [{epoch}/{EPOCHS}] Validation Loss: {avg_val_loss:.6f}")

# Entry point of the script
if __name__ == "__main__":
    main()
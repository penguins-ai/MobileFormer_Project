# @title Mobile-Former 26m Training (Corrected & Runnable)
import os
import sys
import shutil
import subprocess

# ==========================================
# 1. Setup Environment
# ==========================================
# Install specific dependencies for the 2021 research code
# subprocess.run("pip install -q timm==0.4.12 datasets einops", shell = True, check = False)

# Clean start
REPO_DIR = "MobileFormer"
if os.path.exists(REPO_DIR):
    shutil.rmtree(REPO_DIR)

print(f"Cloning https://github.com/kevinz8866/MobileFormer...")
subprocess.run(
    "git clone https://github.com/kevinz8866/MobileFormer.git", shell=True, check=False
)

# ==========================================
# 2. Apply Shims & Patches
# ==========================================
# Create missing files that redirect to the installed timm library
shims = {
    f"{REPO_DIR}/registry.py": "from timm.models import register_model\nfrom timm.models.registry import *",
    f"{REPO_DIR}/features.py": "from timm.models.features import *",
    f"{REPO_DIR}/layers.py": "from timm.models.layers import *",
    f"{REPO_DIR}/hub.py": "from timm.models.hub import *",
    f"{REPO_DIR}/__init__.py": "",
}

print("Creating shim files to fix missing dependencies...")
for file_path, content in shims.items():
    with open(file_path, "w") as f:
        f.write(content)

# Fix relative imports in the downloaded code
print("Patching source code...")
subprocess.run(
    "find MobileFormer -name \"*.py\" -exec sed -i 's/from \.\./from /g' {} +",
    shell=True,
    check=False,
)
subprocess.run(
    "find MobileFormer -name \"*.py\" -exec sed -i 's/from \./from /g' {} +",
    shell=True,
    check=False,
)

# ==========================================
# 3. Import Model
# ==========================================
current_dir = os.getcwd()
try:
    os.chdir(REPO_DIR)
    sys.path.append(os.getcwd())

    from mobile_former import mobile_former_26m

    print("Successfully imported mobile_former_26m")

    # Initialize the smallest model
    model = mobile_former_26m(pretrained=False, drop_rate=0.17)

except ImportError as e:
    print(f"Import failed: {e}")
    raise e
finally:
    os.chdir(current_dir)


# ==========================================
# 4. Adapter for Classification
# ==========================================
class MobileFormerAdapter(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # LazyLinear will determine the input size (192, 1024, etc.) automatically
        # the first time data passes through it.
        self.head = nn.LazyLinear(num_classes)
        self.debug_shape = True

    def forward(self, inputs):
        # The backbone returns a tuple: (Image_Features, Global_Tokens)
        # x: [Batch, Channels, H, W]
        # z: [Tokens, Batch, Dim]  <-- Note the shape!
        x, z = inputs

        batch_size = x.shape[0]

        # Print shape once for debugging
        if self.debug_shape:
            print(f"DEBUG: Backbone Output Shapes -> x:{x.shape}, z:{z.shape}")
            self.debug_shape = False

        # Ensure z is [Batch, Tokens, Dim]
        # If z comes out as [Tokens, Batch, Dim] (which is [6, 32, 192]), we swap it.
        if z.shape[0] != batch_size and z.shape[1] == batch_size:
            z = z.permute(1, 0, 2)

        # Global Average Pooling over the tokens to get a single vector per image
        out = z.mean(dim=1)

        return self.head(out)


# ==========================================
# 5. Configure Model & Dummy Pass
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 100
IMAGE_SIZE = 224

print(f"Adapting model for {NUM_CLASSES} classes on {DEVICE}...")
model.classifier = MobileFormerAdapter(NUM_CLASSES)
model = model.to(DEVICE)

# --- CRITICAL STEP: Initialize LazyLinear ---
# We run one fake image through the model so the LazyLinear layer
# can see the input shape and create the weights.
print("Running dummy pass to initialize parameters...")
with torch.no_grad():
    dummy_input = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
    _ = model(dummy_input)  # Only pass the image!
print("Model Initialized.")
sys.exit()






""" 
# ==========================================
# 6. Dataset Setup
# ==========================================
print("Loading Mini-ImageNet dataset...")
dataset = load_dataset("timm/mini-imagenet")

# Mobile-Former standard normalization
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

train_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ]
)

val_transform = transforms.Compose(
    [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), normalize]
)


def apply_train_transforms(examples):
    examples["pixel_values"] = [
        train_transform(image.convert("RGB")) for image in examples["image"]
    ]
    return examples


def apply_val_transforms(examples):
    examples["pixel_values"] = [
        val_transform(image.convert("RGB")) for image in examples["image"]
    ]
    return examples


# Apply transforms
train_ds = dataset["train"].with_transform(apply_train_transforms)
val_ds = dataset["validation"].with_transform(apply_val_transforms)
test_ds = dataset["test"].with_transform(apply_val_transforms)


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return pixel_values, labels


BATCH_SIZE = 32
train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
)

# ==========================================
# 7. Training Loop
# ==========================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=7.5e-4, weight_decay=0.075)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc="Training", leave=False, mininterval=60.0)
    for images, labels in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        loop.set_postfix(loss=loss.item())

    return running_loss / len(loader), 100.0 * correct / total


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(
            loader, desc="Evaluating", leave=False, mininterval=60.0
        ):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100.0 * correct / total


# ==========================================
# 8. Execute
# ==========================================
EPOCHS = 450
print(f"Starting Training for {EPOCHS} epochs...")

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_acc = evaluate(model, val_loader, criterion)

    print(f"Epoch [{epoch+1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
    if (epoch + 1) % 25 == 0:
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        print(f"Test Accuracy on Epoch {epoch+1}: {test_acc:.2f}%")
    print("-" * 40)

    if (epoch + 1) % 25 == 0:
        torch.save(model, f"./saved_models/{epoch+1}_model.pt")


print("Testing...")
test_loss, test_acc = evaluate(model, test_loader, criterion)
print(f"Final Test Accuracy: {test_acc:.2f}%")
 """
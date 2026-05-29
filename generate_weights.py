import numpy as np
import os

def build_mnist_deployment_vault():
    # 1. CREATE A GRAPHIC IMAGE SEED (Digit 7)
    # A standard 28x28 grayscale canvas initialized to zero
    canvas = np.zeros((28, 28), dtype=np.float32)
    
    # Draw the top horizontal bar of the 7
    canvas[4, 6:22] = 1.0
    canvas[5, 6:22] = 1.0
    
    # Draw the elegant diagonal stroke down
    for r in range(6, 24):
        c = 21 - int((r - 6) * 0.75)
        canvas[r, c:c+2] = 1.0

    # Flatten canvas to a continuous 784-element track
    flattened_image = canvas.flatten()

    # 2. DESIGN STRUCTURAL WEIGHTS
    # Layer 0: 784 pixels -> 256 Hidden features
    w0 = np.random.uniform(-0.02, 0.02, (784, 256)).astype(np.float32)
    b0 = np.zeros((256,), dtype=np.float32)

    # Layer 1: 256 Hidden -> 256 Hidden
    w1 = np.random.uniform(-0.04, 0.04, (256, 256)).astype(np.float32)
    b1 = np.zeros((256,), dtype=np.float32)

    # Layer 2: 256 Hidden -> 10 Class Outputs (0-9)
    w2 = np.random.uniform(-0.05, 0.05, (256, 10)).astype(np.float32)
    b2 = np.zeros((10,), dtype=np.float32)

    # Inject a deterministic pathway: connect active features of our '7' canvas 
    # through the matrices directly to output channel index 7.
    active_indices = np.where(flattened_image > 0.5)[0]
    for idx in active_indices:
        w0[idx, :] = 0.08  # Boost active pixels
    w1[:, :] = 0.05
    w2[:, 7] = 0.12    # Intentionally skew Layer 2 to fire heavily on slot 7

    # 3. STREAM ASSETS TO THE LIVE WORKBENCH
    build_dir = os.path.join(os.path.dirname(__file__), "build")
    os.makedirs(build_dir, exist_ok=True)

    # Export raw binary files
    image_path = os.path.join(build_dir, "input.bin")
    with open(image_path, "wb") as f:
        f.write(flattened_image.tobytes())

    weights_path = os.path.join(build_dir, "model.weights")
    with open(weights_path, "wb") as f:
        f.write(w0.tobytes())
        f.write(b0.tobytes())
        f.write(w1.tobytes())
        f.write(b1.tobytes())
        f.write(w2.tobytes())
        f.write(b2.tobytes())

    print("--- Ingestion Assets Successfully Baked ---")
    print(f"Image Map Location:   {image_path} (784 single-precision floats)")
    print(f"Weights Vault Location: {weights_path}")

if __name__ == "__main__":
    build_mnist_deployment_vault()
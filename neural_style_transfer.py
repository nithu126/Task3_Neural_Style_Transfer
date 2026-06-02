import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import os

# -----------------------------
# Function to load image
# -----------------------------
def load_image(path, image_size=(512, 512)):
    img = Image.open(path)

    img = img.convert("RGB")
    img = img.resize(image_size)

    img = np.array(img)

    img = img.astype(np.float32)[np.newaxis, ...] / 255.0

    return tf.constant(img)


# -----------------------------
# Function to save image
# -----------------------------
def save_image(tensor, filename):

    tensor = tensor * 255
    tensor = np.array(tensor, dtype=np.uint8)

    if tensor.ndim > 3:
        tensor = tensor[0]

    Image.fromarray(tensor).save(filename)


# -----------------------------
# Display images
# -----------------------------
def show_images(content, style, stylized):

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(content[0])
    plt.title("Content Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(style[0])
    plt.title("Style Image")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(stylized[0])
    plt.title("Stylized Output")
    plt.axis("off")

    plt.show()


# -----------------------------
# Main Program
# -----------------------------
def main():

    print("Loading images...")

    content_image = load_image("content.jpg")
    style_image = load_image("style.jpg")

    print("Loading pre-trained NST model...")

    model = hub.load(
        "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
    )

    print("Applying style transfer...")

    stylized_image = model(
        tf.constant(content_image),
        tf.constant(style_image)
    )[0]

    os.makedirs("output", exist_ok=True)

    save_image(
        stylized_image,
        "output/styled_image.jpg"
    )

    print("Output saved at:")
    print("output/styled_image.jpg")

    show_images(
        content_image,
        style_image,
        stylized_image
    )


if __name__ == "__main__":
    main()
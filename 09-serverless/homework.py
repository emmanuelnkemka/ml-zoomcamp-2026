import numpy as np
import onnxruntime as ort
from PIL import Image

def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)

    array = np.asarray(image, dtype=np.float32) / 255.0

    array = (
        array - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)

    return np.transpose(array, (2, 0, 1))[None, ...]
image = Image.open("sample.jpeg").convert("RGB")

tensor = prepare_image(image)

print("Tensor shape:", tensor.shape)
print("Question 3:", round(float(tensor[0, 0, 0, 0]), 3))


session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"]
)

print("Input:", session.get_inputs()[0].name)
print("Input shape:", session.get_inputs()[0].shape)
print("Output:", session.get_outputs()[0].name)

output = session.run(
    ["output"],
    {"input": tensor},
)[0]

probability = float(output.item())

print("Question 4:", round(probability, 3))
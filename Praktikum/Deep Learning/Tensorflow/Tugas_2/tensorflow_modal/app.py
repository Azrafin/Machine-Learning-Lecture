
import modal

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "tensorflow-cpu",
        "numpy",
        "fastapi"
    )
    .add_local_file("model.keras", "/root/model.keras")
)

app = modal.App("fashion-mnist-classifier")


@app.cls(image=image)
@modal.concurrent(max_inputs=10)
class Classifier:

    @modal.enter()
    def load_model(self):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(
            "/root/model.keras"
        )

    @modal.method()
    def predict(self, pixels: list):
        import numpy as np

        x = np.array(pixels, dtype=np.float32) / 255.0
        x = x.reshape(1, 28, 28, 1)

        probs = self.model.predict(x, verbose=0)[0]
        k = int(probs.argmax())

        return {
            "class": CLASS_NAMES[k],
            "confidence": float(probs[k])
        }


@app.function(image=image)
@modal.asgi_app()
def web():
    from fastapi import FastAPI
    from pydantic import BaseModel

    web_app = FastAPI()
    classifier = Classifier()

    class InputData(BaseModel):
        pixels: list

    @web_app.post("/predict")
    async def predict(data: InputData):
        return classifier.predict.remote(data.pixels)

    return web_app

from flask import Flask, render_template, request
import pandas as pd
import os
import uuid
from PIL import Image
from transformers import pipeline

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load food dataset
food_data = pd.read_csv("food_data.csv")

# Load AI food recognition model
print("Loading food recognition model...")

model = pipeline(
    "image-classification",
    model="nateraw/vit-base-food101"
)

print("Food recognition model loaded successfully!")


# Format food name
def format_food_name(name):
    return name.replace("_", " ").title()


# Recognize food from image
def recognize_food(image_path):

    image = Image.open(image_path).convert("RGB")

    predictions = model(image)

    return predictions[:3]


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Food analyzer page
@app.route("/analyzer", methods=["GET", "POST"])
def analyzer():

    result = None
    error = None
    uploaded_image = None
    predictions_list = []
    recognized_food = None

    if request.method == "POST":

        file = request.files.get("food_image")

        if not file or file.filename == "":
            error = "Please select a food image."

        else:

            extension = file.filename.rsplit(".", 1)[-1].lower()

            if extension not in ["jpg", "jpeg", "png"]:
                error = "Please upload JPG, JPEG, or PNG images."

            else:

                try:

                    # Save uploaded image
                    filename = str(uuid.uuid4()) + "." + extension

                    image_path = os.path.join(
                        UPLOAD_FOLDER, filename
                    )

                    file.save(image_path)

                    uploaded_image = filename

                    # AI prediction
                    predictions = recognize_food(image_path)

                    # Store top 3 predictions
                    for item in predictions:

                        predictions_list.append({
                            "name": format_food_name(item["label"]),
                            "confidence": round(item["score"] * 100, 2)
                        })

                    # Highest prediction
                    predicted_food = format_food_name(
                        predictions[0]["label"]
                    )

                    recognized_food = predicted_food

                    # Match with nutrition CSV
                    food_row = food_data[
                        food_data["Food"].astype(str).str.lower()
                        == predicted_food.lower()
                    ]

                    if not food_row.empty:

                        result = food_row.iloc[0].to_dict()

                    else:

                        error = (
                            "AI recognized this food as "
                            + predicted_food
                            + ", but nutrition information "
                            + "is not available."
                        )

                except Exception as e:

                    error = "Something went wrong while analyzing the image."

                    print("Image analysis error:", e)

    return render_template(
        "analyzer.html",
        result=result,
        error=error,
        uploaded_image=uploaded_image,
        predictions=predictions_list,
        recognized_food=recognized_food
    )


# Nutrition page
@app.route("/nutrition")
def nutrition():

    foods = food_data.to_dict(orient="records")

    return render_template("nutrition.html", foods=foods)


# About page
@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)

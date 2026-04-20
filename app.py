from flask import Flask, render_template, request
from predict import predict
from gradcam import generate_gradcam
import os

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    gradcam_path = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            filepath = os.path.join("uploads", file.filename)
            file.save(filepath)

            result, confidence = predict(filepath)
            gradcam_path = generate_gradcam(filepath)

    return render_template("index.html",
                           result=result,
                           confidence=confidence,
                           gradcam=gradcam_path)

if __name__ == "__main__":
    app.run(debug=True)
# from flask import Flask, render_template, request
# from predict import predict
# import os

# app = Flask(__name__)

# @app.route("/", methods=["GET", "POST"])
# def index():
#     result = None

#     if request.method == "POST":
#         file = request.files["file"]

#         if file:
#             filepath = os.path.join("uploads", file.filename)
#             file.save(filepath)

#             result = predict(filepath)

#     return render_template("index.html", result=result)

# if __name__ == "__main__":
#     app.run(debug=True)
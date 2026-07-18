import logging
import os

from flask import Flask, render_template, request

from functions import answer_question, classify_text, generate_translation


app = Flask(__name__)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


@app.get("/")
def home():
    return render_template("home.html")


@app.post("/")
def run_pipeline():
    question = request.form.get("text", "").strip()
    if not question:
        return render_template("home.html", error="Please enter an Arabic question."), 400

    try:
        classification = classify_text(question)
        answer = answer_question(question)
        translated_question = generate_translation(question)
        translated_answer = generate_translation(answer)
    except Exception as exc:  # Surface a friendly message while logging details.
        app.logger.exception("The NLP pipeline failed")
        return render_template(
            "home.html",
            error=f"The pipeline could not complete: {exc}",
            previous_text=question,
        ), 503

    return render_template(
        "result.html",
        text=question,
        predicted_class=classification["predicted_class"],
        confidence=f'{classification["confidence"]:.2%}',
        answer=answer,
        translated_question=translated_question,
        translated_answer=translated_answer,
    )


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1")

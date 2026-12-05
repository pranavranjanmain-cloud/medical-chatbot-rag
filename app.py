
from flask import Flask, render_template, request, jsonify

from src.rag_chain import build_rag_chain

# 1. Create Flask application
app = Flask(__name__)

# 2. Build the RAG chain once when the server starts
print("Initializing Medical Chatbot...")
rag_chain = build_rag_chain()
print("Medical Chatbot is ready!")


# 3. Home route - displays the website
@app.route("/")
def home():
    return render_template("index.html")


# 4. Chat route - receives user questions
@app.route("/chat", methods=["POST"])
def chat():

    try:
        # Get the question from the frontend
        data = request.get_json()

        query = data.get("question", "").strip()

        # Validate the question
        if not query:
            return jsonify({
                "error": "Please enter a question."
            }), 400

        # Generate answer using RAG
        response = rag_chain.invoke(query)

        # Send answer back to frontend
        return jsonify({
            "answer": response
        })

    except Exception as e:
        print("Error:", str(e))

        return jsonify({
            "error": "Something went wrong. Please try again."
        }), 500


# 5. Start Flask server
if __name__ == "__main__":
    app.run(debug=True)

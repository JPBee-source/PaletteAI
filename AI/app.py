from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import io
import numpy as np
from sklearn.cluster import KMeans
from openai import OpenAI
import os
import json

app = Flask(__name__)

# ---------- OPENAI CLIENT ----------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------- FRONTEND ----------
@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/style.css")
def css():
    return send_from_directory(".", "style.css")

# ---------- COLOR EXTRACTION ----------
def extract_dominant_colors(image_bytes, k=5):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((200, 200))

    pixels = np.array(img).reshape(-1, 3)

    kmeans = KMeans(n_clusters=k, n_init=10)
    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_.astype(int)

    return [
        "#{:02x}{:02x}{:02x}".format(r, g, b)
        for r, g, b in colors
    ]

# ---------- OPENAI (NEW API, SAFE JSON) ----------
def enhance_with_ai(colors):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    prompt = f"""
You are a professional color theorist and UI/UX designer.

Given these dominant HEX color palettes extracted from an image:
{colors}


Your task:
1. TITLE
   - Minimum TWO words
   - Describes the overall color palette style or mood
   - Example: "Ocean Calm", "Urban Night Contrast"

2. DESCRIPTION
   - Explain how the colors are used in the image
   - Example:
     - Blue for sky or ocean
     - Green for nature
     - Dark colors for shadows or depth
   - Describe their visual role clearly

3. SUGGESTIONS
   - Suggest where this palette works best:
     - Website design
     - Presentation slides
     - Branding
     - Mobile app UI
   - Suggest ONE compatible or secondary palette
     - Example: "A warm neutral palette with beige and soft gray would complement this well."

⚠️ Return ONLY valid JSON.
⚠️ No markdown.
⚠️ No extra text.

Required JSON format:
{{
  "title": "string (at least 2 words)",
  "description": "string",
  "suggestions": [
    "string",
    "string",
    "string"
  ]
}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    content = response.choices[0].message.content.strip()

    try:
        return json.loads(content)
    except Exception:
        return {
            "title": "Balanced Color Palette",
            "description": "The colors work together to define the main elements of the image.",
            "suggestions": [
                "This palette is suitable for website and presentation designs.",
                "It works well for clean and modern user interfaces.",
                "A soft neutral palette with white, beige, and light gray would complement it."
            ]
        }



# ---------- API ----------
@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_bytes = request.files["image"].read()
        palette = extract_dominant_colors(image_bytes)
        ai_data = enhance_with_ai(palette)

        return jsonify({
            "palette": palette,
            "title": ai_data["title"],
            "description": ai_data["description"],
            "suggestions": ai_data["suggestions"]
        })

    except Exception as e:
        print("🔥 BACKEND ERROR:", e)
        return jsonify({
            "palette": [],
            "title": "Error",
            "description": "Backend failed safely.",
            "suggestions": []
        })

if __name__ == "__main__":
    print("OPENAI KEY FOUND:", bool(os.getenv("OPENAI_API_KEY")))
    app.run(host="0.0.0.0", port=3000, debug=True)

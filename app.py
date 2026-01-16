from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import subprocess
import sys
import json
import shutil

app = Flask(__name__)
CORS(app)  
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    user_id = request.remote_addr.replace(":", "_")  # Safer folder name
    input_dir = f"./input/{user_id}"
    output_dir = f"./output_gsa/{user_id}"
    
    try:
        # Delete existing directories if they exist
        if os.path.exists(input_dir):
            shutil.rmtree(input_dir)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        
        # Create fresh directories
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        return jsonify({"error": f"Failed to create directories: {str(e)}"}), 500

    file_path = os.path.join(input_dir, file.filename)
    try:
        file.save(file_path)
    except Exception as e:
        return jsonify({"error": f"Failed to save file: {str(e)}"}), 500
    
    try:
        result = subprocess.run(
            [sys.executable, "pipeline_idk.py", file_path],
            check=False,
            capture_output=True,
            text=True
        )
        try:
            output_data = json.loads(result.stdout)
        except json.JSONDecodeError:
            return jsonify({
                "error": "Pipeline returned invalid JSON",
                "stdout": result.stdout,
                "stderr": result.stderr
            }), 500

    except json.JSONDecodeError as e:
        return jsonify({"error": "Invalid JSON returned from pipeline"}), 500

    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500

    past_performance_links = output_data.get("past_performance_links", [])
    formatted_past_links = [
        {
            "rank": link1.get("rank", "N/A"),
            "agency": link1.get("agency", "N/A"),
            "Name": link1.get("Name", "N/A"),
            "link": link1.get("link", "#")
        }
        for link1 in past_performance_links
    ]
    response = {
        "message": output_data.get("error", "Processing completed"),
        "past_performance_links": formatted_past_links
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0', port=5000)
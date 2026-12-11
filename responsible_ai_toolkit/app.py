from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from aif360.metrics import BinaryLabelDatasetMetric
import os
import re
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import matplotlib
import openai
from dotenv import load_dotenv
from pathlib import Path
from tempfile import NamedTemporaryFile
matplotlib.use('Agg')
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = Path(app.instance_path) / "uploads"
DATA_DIR = Path(app.instance_path) / "data"

@app.before_request
def require_local_access():
    # This demo shares one dataset and fixed output files. It is not multi-user.
    # Accept alternate local development ports without trusting arbitrary Host names.
    local_host = re.fullmatch(
        r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", request.host
    )
    if request.remote_addr not in {"127.0.0.1", "::1"} or not local_host:
        return "This demo only accepts local requests.", 403
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if (origin and origin != request.host_url.rstrip("/")) or request.headers.get("Sec-Fetch-Site") == "cross-site":
            return "Cross-origin requests are not allowed.", 403

# Route: Home Page
@app.route('/')
def home():
    return render_template('index.html')

def calculate_bias(features, target):
    from aif360.datasets import BinaryLabelDataset
    from aif360.metrics import BinaryLabelDatasetMetric

    # Dynamic column naming based on the number of features
    column_names = [f'Feature_{i}' for i in range(features.shape[1])]

    # Create DataFrame from features and target
    df = pd.DataFrame(features, columns=column_names)
    df['Target'] = target  # Add target column to DataFrame

    # Define privileged and unprivileged groups
    privileged_group = [{'Feature_0': 1}]  # Replace with the index of the protected attribute
    unprivileged_group = [{'Feature_0': 0}]  # Replace with the index of the protected attribute

    # Create BinaryLabelDataset
    dataset = BinaryLabelDataset(
        df=df,
        label_names=['Target'],  # Name of the target column
        protected_attribute_names=['Feature_0'],  # Replace with the actual protected attribute
        favorable_label=1,
        unfavorable_label=0
    )

    # Compute fairness metrics
    metric = BinaryLabelDatasetMetric(
        dataset,
        privileged_groups=privileged_group,
        unprivileged_groups=unprivileged_group
    )

    return {
        'Disparate Impact': metric.disparate_impact(),
        'Statistical Parity Difference': metric.statistical_parity_difference()
    }

def visualize_bias(original_bias, combined_bias, plots_dir):
    metrics = ['Disparate Impact', 'Statistical Parity Difference']
    original_values = [original_bias[metric] for metric in metrics]
    combined_values = [combined_bias[metric] for metric in metrics]

    plt.figure(figsize=(10, 6))
    bar_width = 0.35
    x = np.arange(len(metrics))

    plt.bar(x, original_values, width=bar_width, label='Original Data', color='blue')
    plt.bar(x + bar_width, combined_values, width=bar_width, label='Combined Data', color='orange')
    plt.xticks(x + bar_width / 2, metrics)
    plt.ylabel('Metric Value')
    plt.title('Bias Metrics: Original vs Combined Data')
    plt.legend()

    plot_path = os.path.join(plots_dir, 'bias_comparison.png')
    plt.savefig(plot_path)
    plt.close()

# Route: Upload Dataset
@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get("file")
    if not file or Path(file.filename).suffix.lower() != ".csv":
        return "Select a CSV file.", 400
    folder = app.config["UPLOAD_FOLDER"]
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Never trust or reflect the client-supplied filename.
    with NamedTemporaryFile(dir=folder, delete=False) as upload_file:
        temp_path = Path(upload_file.name)
        try:
            file.save(upload_file)
            upload_file.flush()
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(folder / "dataset.csv")
    finally:
        temp_path.unlink(missing_ok=True)
    return "Dataset uploaded successfully."

# Route: Data Preprocessing
@app.route('/preprocess', methods=['POST'])
def preprocess():
    file_path = app.config["UPLOAD_FOLDER"] / "dataset.csv"
    if not file_path.is_file():
        return "No file uploaded.", 400
    try:
        data = pd.read_csv(file_path)
    except (ValueError, UnicodeError):
        return "The uploaded file is not a readable CSV dataset.", 400

    # Handle missing values for numeric columns
    numeric_cols = data.select_dtypes(include=['number']).columns
    data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())

    # Handle missing values for non-numeric columns
    non_numeric_cols = data.select_dtypes(exclude=['number']).columns
    data[non_numeric_cols] = data[non_numeric_cols].fillna(data[non_numeric_cols].mode().iloc[0])

    # Encode categorical columns (e.g., Gender, Married)
    if 'Gender' in data.columns:
        data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})
    if 'Married' in data.columns:
        data['Married'] = data['Married'].map({'Yes': 1, 'No': 0})
    if 'Loan_Status' in data.columns:
        data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

    # Save preprocessed data
    DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    processed_path = DATA_DIR / 'preprocessed_data.csv'
    data.to_csv(processed_path, index=False)

    return jsonify({"message": "Data preprocessed successfully!"})


# Route: Generate Synthetic Data (GAN)
@app.route('/generate_data', methods=['POST'])
def generate_data():
    # Load the preprocessed dataset
    preprocessed_path = DATA_DIR / 'preprocessed_data.csv'
    if not os.path.exists(preprocessed_path):
        return render_template('index.html', message="Preprocessed data not found.")

    # Load data and ensure only numeric columns
    data = pd.read_csv(preprocessed_path)
    numeric_data = data.select_dtypes(include=['number'])
    X = numeric_data.values
    target_column = 'Loan_Status'  # Replace with your target column name
    target = data[target_column].values

    # Define GAN model
    input_dim = X.shape[1]
    generator = Sequential([
        Dense(128, input_dim=input_dim, activation='relu'),
        Dense(256, activation='relu'),
        Dense(input_dim, activation='tanh')
    ])
    generator.compile(optimizer='adam', loss='binary_crossentropy')

    # Generate synthetic data
    num_samples = X.shape[0]
    noise = np.random.normal(0, 1, (num_samples, input_dim))
    synthetic_data = generator.predict(noise)

    # Combine original and synthetic data
    combined_data = np.vstack([X, synthetic_data])
    combined_target = np.hstack([target, target])  # Duplicate target for synthetic data

    # Save synthetic data
    synthetic_path = DATA_DIR / 'synthetic_data.csv'
    pd.DataFrame(synthetic_data, columns=numeric_data.columns).to_csv(synthetic_path, index=False)

    # Compare distributions
    original_mean = np.mean(X, axis=0).tolist()
    synthetic_mean = np.mean(synthetic_data, axis=0).tolist()

    # Create visualizations for distributions
    plots_dir = os.path.join('static', 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    for i, column in enumerate(numeric_data.columns):
        plt.figure(figsize=(8, 6))
        plt.hist(X[:, i], bins=20, alpha=0.5, label='Original', color='blue')
        plt.hist(synthetic_data[:, i], bins=20, alpha=0.5, label='Synthetic', color='orange')
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.legend()
        plot_path = os.path.join(plots_dir, f"feature_{i}_comparison.png")
        plt.savefig(plot_path)
        plt.close()

    # Calculate and visualize bias metrics
    original_bias = calculate_bias(X, target)
    combined_bias = calculate_bias(combined_data, combined_target)
    visualize_bias(original_bias, combined_bias, plots_dir)

    return render_template(
        'index.html',
        message="Synthetic data generated successfully! Visualizations created.",
        original_mean=f"Original Data Mean: {original_mean}",
        synthetic_mean=f"Synthetic Data Mean: {synthetic_mean}",
        plots=os.listdir(plots_dir)
    )

# Route: Train Predictive Model
@app.route('/train_model', methods=['POST'])
def train_model():
    # Load synthetic data and target variable
    synthetic_data_path = DATA_DIR / 'synthetic_data.csv'
    preprocessed_data_path = DATA_DIR / 'preprocessed_data.csv'

    if not os.path.exists(synthetic_data_path) or not os.path.exists(preprocessed_data_path):
        return render_template('index.html', message_1="Synthetic or preprocessed data not found.")

    X = pd.read_csv(synthetic_data_path).values
    y = pd.read_csv(preprocessed_data_path)['Loan_Status'].values

    # Ensure target variable has the same length as synthetic data
    if X.shape[0] != y.shape[0]:
        return render_template('index.html', message_1="Synthetic data and target variable sizes do not match.")

    # Train-test split
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train logistic regression model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Render template with results
    return render_template(
        'index.html',
        message_1="Model trained successfully!",
        accuracy=f"Accuracy: {accuracy * 100:.2f}%"
    )

@app.route('/explain_bias', methods=['POST'])
def explain_bias():
    try:
        if not openai.api_key:
            return jsonify({"error": "Bias explanations are not configured."}), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "A JSON object is required."}), 400
        original_bias = data.get('original_bias')
        combined_bias = data.get('combined_bias')

        if not original_bias or not combined_bias:
            raise ValueError("Bias metrics are missing in the request.")

        # Prepare the prompt
        prompt = f"""
        I have calculated bias metrics for a dataset. The metrics are:
        Original Dataset:
        - Disparate Impact: {original_bias['Disparate Impact']}
        - Statistical Parity Difference: {original_bias['Statistical Parity Difference']}
        Combined Dataset:
        - Disparate Impact: {combined_bias['Disparate Impact']}
        - Statistical Parity Difference: {combined_bias['Statistical Parity Difference']}

        Explain these results in simple terms. What do they indicate about fairness in loan approvals? How has the synthetic data impacted fairness? Provide suggestions for improving fairness further.
        """

        # Call OpenAI API
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that explains AI fairness metrics."},
                {"role": "user", "content": prompt}
            ]
        )
        explanation = response['choices'][0]['message']['content']

        return jsonify({"explanation": explanation})

    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Invalid bias metrics."}), 400
    except Exception:
        return jsonify({"error": "Could not generate an explanation."}), 502

@app.route('/get_bias_metrics', methods=['GET'])
def get_bias_metrics():
    try:
        # Assuming the bias metrics are already calculated during the data generation step
        preprocessed_path = DATA_DIR / 'preprocessed_data.csv'
        synthetic_data_path = DATA_DIR / 'synthetic_data.csv'

        if not os.path.exists(preprocessed_path) or not os.path.exists(synthetic_data_path):
            return jsonify({"error": "Preprocessed or synthetic data not found."})

        # Load original and synthetic data
        original_data = pd.read_csv(preprocessed_path).select_dtypes(include=['number']).values
        synthetic_data = pd.read_csv(synthetic_data_path).values

        # Assuming target is Loan_Status
        target = pd.read_csv(preprocessed_path)['Loan_Status'].values
        combined_data = np.vstack([original_data, synthetic_data])
        combined_target = np.hstack([target, target])

        # Calculate bias metrics
        original_bias = calculate_bias(original_data, target)
        combined_bias = calculate_bias(combined_data, combined_target)

        return jsonify({
            "original_bias": original_bias,
            "combined_bias": combined_bias
        })

    except Exception:
        return jsonify({"error": "Could not calculate the bias metrics."}), 500


if __name__ == '__main__':
    app.run(host="127.0.0.1", debug=False)

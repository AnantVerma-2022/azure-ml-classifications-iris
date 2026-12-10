# Iris Flower Classification using Machine Learning and Streamlit

## Project Overview

This project predicts the species of an Iris flower using a Machine Learning classification model. The application is built with Streamlit and allows users to input flower measurements and receive real-time predictions.

The project demonstrates the complete Machine Learning lifecycle, including:

- Data collection and exploration
- Data preprocessing
- Model training and evaluation
- Model serialization
- Web application development using Streamlit
- Containerization using Docker
- Deployment using Azure Container Registry (ACR) and Azure Container Apps

---

## Dataset

The project uses the famous Iris Dataset containing the following features:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

Target Classes:

- Iris Setosa
- Iris Versicolor
- Iris Virginica

---

## Project Structure

```text
iris-classification/
│
├── app/
│   ├── app.py
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── Iris.csv
│   ├── startup.sh
│   └── models/
│       ├── Iris_model.pkl
│       └── model_metrics.json
│
├── data/
│
├── notebook/
│
├── models/
│
└── README.md
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit
- Docker
- Azure Machine Learning
- Azure Container Registry (ACR)
- Azure Container Apps

---

## Model Training Workflow

1. Load Dataset
2. Perform Exploratory Data Analysis (EDA)
3. Preprocess Data
4. Split Data into Training and Testing Sets
5. Train Classification Model
6. Evaluate Performance
7. Save Model using Joblib
8. Deploy using Streamlit

---

## Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux/Mac

```bash
source venv/bin/activate
```

Install Dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit Application

```bash
streamlit run app.py
```

Application will run on:

```text
http://localhost:8501
```

---

## Docker Deployment

### Build Docker Image

```bash
docker build -t iris-classification-app .
```

### Run Docker Container

```bash
docker run -d -p 8501:8501 --name iris-test iris-classification-app
```

### Check Running Containers

```bash
docker ps
```

---

## Azure Container Registry (ACR)

Login to ACR:

```bash
az acr login --name <acr-name>
```

Tag Docker Image:

```bash
docker tag iris-classification-app:latest \
<acr-name>.azurecr.io/iris-classification-app:v1
```

Push Image:

```bash
docker push \
<acr-name>.azurecr.io/iris-classification-app:v1
```

---

## Azure Container Apps Deployment

Create Container App:

```bash
az containerapp create \
  --name iris-classification-app \
  --resource-group <resource-group> \
  --environment <container-app-environment> \
  --image <acr-name>.azurecr.io/iris-classification-app:v1 \
  --target-port 8501 \
  --ingress external
```

---

## Sample Prediction

Input:

```text
Sepal Length = 5.1
Sepal Width  = 3.5
Petal Length = 1.4
Petal Width  = 0.2
```

Output:

```text
Iris Setosa
```

---

## Future Enhancements

- Model comparison dashboard
- Hyperparameter tuning
- Multi-model ensemble prediction
- CI/CD using GitHub Actions
- Azure ML Model Registry integration
- Application monitoring and logging

---

## Author

**Anant Verma**

Technical Trainer – AI  
GL Bajaj Institute of Technology and Management

Areas of Interest:
- Machine Learning
- Generative AI
- Agentic AI
- Cloud AI (Azure & AWS)
- AI in Healthcare

---

## License

This project is licensed under the MIT License.

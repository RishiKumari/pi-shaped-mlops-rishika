# Iris ML Model Deployment using Flask & Docker
### **Author:** Rishika Kumari  

## **Assignment Objective**

To build and deploy a machine learning model as a RESTful API using Flask and Docker. The project demonstrates the complete lifecycle of model development, deployment, and containerization.


## **Project Overview**

This project uses the Iris Flower Dataset to classify flowers into three species — Setosa, Versicolor, and Virginica — based on sepal and petal measurements.
A Scikit-learn model is trained, serialized, and served using a Flask REST API, then containerized using Docker for production-like deployment.

## **Tech Stack**

- Python 3.10
- Flask
- Scikit-learn
- Pandas
- Joblib
- Docker

## **Dataset Details**
**Dataset:** Iris Flower Dataset (Built-in to Scikit-learn)

The dataset contains 150 samples of iris flowers with **4 features** and **3 target classes**.

**Features:**
- Sepal Length  
- Sepal Width  
- Petal Length  
- Petal Width  

**Target Classes:**
- Setosa  
- Versicolor  
- Virginica  

## **Project Structure**

```python
mlops/
│
├── app.py 
├── train_model.py 
├── requirements.txt 
├── Dockerfile 
├── artifacts/
│ └── model.pkl 
└── README.md
```


---

## **Setup & Installation (Local Environment)**

### **Step 1: Clone the repository**
```bash
https://github.com/RishiKumari/pi-shaped-mlops-rishika.git

cd pi-shaped-mlops-rishika
```
### **Step 2: Create and activate virtual environment**
```
sudo apt install python3.12-venv -y
python3 -m venv venv
source venv/bin/activate
```

### **Step 3: Install dependencies**
```
pip install -r requirements.txt
```
## **Train and Save the Model**

```
python train_model.py
```
This will:

 - Load and split the dataset

 - Train the model on the training set

 - Evaluate accuracy

 - Save the trained model to: **artifacts/model.pkl**
    
## **Run the Flask API Locally**
 Start the Flask server:
  ```
     python app.py
  ```

## **API Endpoints**
 - **GET /** - Returns API information.

- **GET /health** - Health check endpoint: 
    ``` 
    curl http://127.0.0.1:5000/health
   ```
- **POST /predict** - 
   Accepts JSON input and returns predictions.
 ```
   curl -X POST -H "Content-Type: application/json" \
   -d '{"features": [6.1, 2.8, 4.7, 1.2]}' \ 
   http://127.0.0.1:5000/predict
```
   **you can get response like: {"prediction": ["versicolor"]}**

## 🐳**Run with Docker**
## **Step 1: Build Docker Image**
```
sudo docker build -t iris-ml-api .
```
## **Step 2: Run Docker Container**
```
sudo docker run -p 5000:5000 iris-ml-api
```
- To test, run the below curl command in terminal :
    ```
   curl -X POST -H "Content-Type: application/json" \
   -d '{"features": [5.1, 3.5, 1.4, 0.2]}' \
   http://127.0.0.1:5000/predict
   ```
   **you can get response like: {"prediction": ["setosa"]}**

## **Core Concept Questions with Answers**
## 1.Difference between model training and model deployment?
- Model training is the process of learning patterns from data to create a predictive model. Model deployment makes that trained model available via an API for real-world use.

## 2.Why do we save trained models using joblib or pickle?
- To persist the model to disk so we can reuse it later without retraining.

## 3. Advantages of serving ML models through REST APIs?

- REST APIs make models easily accessible across applications and platforms using simple HTTP requests.

## 4. Purpose of each HTTP method (GET, POST)?
- GET retrieves data; POST sends data (like input features) for processing or prediction.

## 5. What is Docker, and why is containerization important?
- Docker packages the app and its dependencies into isolated containers ensuring consistency across all environments.

## 6. How does Docker ensure consistency?
- It includes the same environment setup, libraries, and configurations inside a container image that runs identically everywhere.

## 7. Role of requirements.txt?
- Lists project dependencies for reproducible installations in local and Docker environments.

## 8. Why expose ports in Docker?
- To make the app accessible outside the container (Flask runs on port 5000).

## 9. How to scale to 1000 requests/sec?
- Use multiple containers behind a load balancer (Kubernetes, Gunicorn workers), caching, and horizontal scaling.

## 10. Security considerations for ML APIs?

Validate inputs, sanitize requests, implement authentication, use HTTPS, and avoid exposing model internals.

## Contributing

Pull requests are welcome. For major changes, please open an issue first
to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

[MIT](https://choosealicense.com/licenses/mit/)
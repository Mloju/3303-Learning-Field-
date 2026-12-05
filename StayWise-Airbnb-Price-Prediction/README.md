# 🏡 StayWise: Airbnb Price Prediction

## 1. Introduction

For this project, I worked as a Data Scientist at StayWise, a fictional vacation rental company that wants to make it easier for hosts to decide how much to charge for their properties.

One thing I found interesting about Airbnb listings is that price can depend on several things, such as the location, type of room, number of reviews and how often the property is available. The goal of this project was to build a machine learning model that could look at these details and estimate how much a property should cost per night.

The dataset used was the New York City Airbnb dataset from 2019; I stored the data in AWS S3, prepared it for machine learning, trained different models and used MLflow to keep track of their performance. I also built a small Streamlit application to have a visual display where a user can enter property details and receive a predicted nightly price.

## 2. What I Wanted to Achieve

I divided the project into a few main activities:

- Retrieve the Airbnb dataset from AWS S3.
- Understand the dataset and identify problems that needed to be fixed.
- Clean the data and prepare it for machine learning.
- Train and compare different regression models.
- Use MLflow to record model experiments and register the selected model.
- Build an application that allows users to test the model.

## 3. Tools and Technologies

These are the tools I used and what I used each one for:

| Tool | How I used it |
|---|---|
| Python | To write the project code |
| Pandas and NumPy | To clean and work with the dataset |
| Scikit-learn | To prepare the data and train machine learning models |
| Matplotlib and Seaborn | To create charts and understand the data |
| AWS S3 | To store the original dataset |
| Boto3 | To connect Python to AWS S3 and retrieve the dataset |
| MLflow | To track experiments, compare results and register the model |
| Streamlit | To build the interactive prediction application |

## 4. Dataset and AWS S3 Storage

I used the New York City Airbnb Open Data from 2019.

The original dataset contained **48,895 rows and 16 columns**. Each row represents an Airbnb listing, while the columns describe different details about that property.

Some of the information included:

- Neighbourhood and neighbourhood group
- Latitude and longitude
- Room type
- Minimum number of nights
- Number of reviews
- Reviews per month
- Host's total listings
- Availability throughout the year
- Nightly price

I first stored the original dataset in an AWS S3 bucket. This allowed me to retrieve the data directly from cloud storage instead of depending on a local copy. I used Boto3 to connect Python to AWS S3 and download the dataset when needed.

**S3 dataset location:**

`s3://staywise-airbnb-data-2026/airbnb/raw_data/AB_NYC_2019_data.csv`

## 5. Understanding and Cleaning the Data

Before training any model, I wanted to understand what I was working with. I started by checking the dataset for missing values, duplicate records and unusual prices.

Here are some of the things I discovered:

**Missing values**

Some listings did not have a name or host name. There were also 10,052 missing values in both `last_review` and `reviews_per_month`.

After investigating, I discovered that these 10,052 listings had zero reviews. This meant that the missing review information was not necessarily a mistake. These properties simply had not received reviews. Instead of removing these listings, I replaced missing `reviews_per_month` values with zero and created a new feature called `has_review`. This feature helps the model identify whether a property has received at least one review.

**Duplicate records**

I checked for duplicate rows and found none.

**Zero-price listings**

I found 11 listings with a price of zero. Since the model is supposed to predict a positive nightly price, I removed these records.

After removing them, the dataset contained **48,884 listings**.

**Outliers**

I also investigated properties with unusually high prices. Some listings had prices above $5,000 per night. I did not automatically remove all expensive listings because a high price does not always mean that the data is incorrect. Some properties could genuinely be luxury rentals. My decision was to investigate these values rather than remove potentially useful information.

## 6. Preparing the Data for Machine Learning

After cleaning the data, I needed to prepare it so the machine learning models could understand it.

One challenge was that the dataset contained both numerical and categorical information.

For example, latitude and longitude are numerical values, while neighbourhood group and room type are categories.

I handled these differently:

**Numerical features**

I used median imputation to handle missing numerical values and StandardScaler to put numerical features on a similar scale.

**Categorical features**

I used the most frequent value to fill missing categories and One-Hot Encoding to convert categories into numerical values that the models could understand. I then separated the data into training and testing sets using an 80/20 split. The training data was used to teach the models, while the testing data was used to check how well they performed on data they had not seen before.

## 7. Model Development and Comparison

I trained three regression models to see which one could produce the best price estimates.

Rather than choosing a model based on its name or popularity, I compared their actual results.

The models I tested were:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

### Model Results

These were the results I obtained from the test dataset:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | $71.03 | $185.35 | 0.1419 |
| Random Forest | $65.39 | $184.44 | 0.1503 |
| Gradient Boosting | $66.49 | $182.60 | 0.1672 |

I used three measurements to compare the models.

**MAE (Mean Absolute Error):** This tells me how far the model's predictions were from the actual prices on average. For example, the Random Forest model had an MAE of $65.39. This means its predictions were off by approximately $65.39 per listing on average.

**RMSE (Root Mean Squared Error):** This measures prediction errors too, but it gives more weight to larger mistakes. Gradient Boosting had the lowest RMSE of $182.60.

**R² (R-squared):** This tells me how much of the variation in listing prices the model was able to explain. Gradient Boosting achieved an R² of 0.1672, meaning it explained approximately 16.72% of the variation in the test prices.

### Which model performed best?

The results showed that Random Forest had the lowest MAE, while Gradient Boosting had the lowest RMSE and the highest R². I selected Gradient Boosting as my overall model because it performed best on RMSE and R². However, the R² result also showed me that the model still has room for improvement. It does not explain most of the differences in Airbnb prices, so I would not describe its predictions as highly accurate.

## 8. Experiment Tracking with MLflow

After training the models, I used MLflow to record and compare my experiments. I wanted to keep a record of what I trained, how each model performed and which model I eventually selected. MLflow helped me organise this information in one place instead of relying only on printed results in my terminal. I logged the model runs, their performance metrics and model artifacts and registered my selected model under the name: `StayWise-Price-Predictor`

The registered model has two versions. Version 2 contains the complete machine learning pipeline, including data cleaning, preprocessing and the Gradient Boosting model.

### MLflow Experiment Results

![MLflow experiment runs](Documentation/mlflow_experiments.png) # Attached in documentation folder 

### MLflow Model Registry

![Registered StayWise model](Documentation/mlflow_model_registry.png)  # Attached in documentation folder 

## 9. Building the StayWise Application

After registering the complete pipeline, I connected it to a Streamlit application.

The application allows a user to enter information about an Airbnb property, including:

- Neighbourhood group
- Neighbourhood
- Room type
- Minimum nights
- Number of reviews
- Reviews per month
- Host's total listings
- Availability throughout the year

I also made the neighbourhood dropdown depend on the selected neighbourhood group. For example, when Brooklyn is selected, the user only sees neighbourhoods that belong to Brooklyn. Once the user enters the property details and clicks Predict Nightly Price, the application sends the information through the registered MLflow pipeline and displays the estimated price.

## 10. How to Run the Project

### Clone the repository

```bash
git git clone https://github.com/Mloju/3303-Learning-Field-.git
cd StayWise-Airbnb-Price-Prediction
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install the required packages

```bash
python3 -m pip install -r requirements.txt
```

### Configure AWS credentials

Configure your AWS credentials locally using the AWS CLI. The project uses Boto3 to retrieve the dataset from the S3 bucket. You will need appropriate access to the bucket. 

### Run the data analysis

```bash
python3 eda.py
```

### Run the MLflow tracking

```bash
python3 full_pipeline.py
```

### Start the MLflow dashboard

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://127.0.0.1:5000` in your browser.

### Run the Streamlit application

Open another terminal, activate the virtual environment and run:

```bash
python3 -m streamlit run app.py
```

Open the local URL displayed in your terminal.

**Note:** The Streamlit application loads the registered model from the local MLflow tracking database. The MLflow database and model artifacts must be available locally for the application to work. Very Importatn ^^

## 11. Project Structure

```text
StayWise-Airbnb-Price-Prediction/
│
├── app.py
├── preprocessing.py
├── model_preprocessing.py
├── train.py
├── compare_models.py
├── gradient_boosting.py
├── full_pipeline.py
├── mlflow_tracking.py
├── predict.py
├── download_data.py
├── eda.py
│
├── price_distribution.png
├── price_by_room_type.png
├── Final Outlook.png
├── MLflow_model_registry.png
├── MLflow_model_experiment.png
│
├── mlflow_experiments.png
├── mlflow_model_registry.png
│
├── requirements.txt
├── .gitignore
└── README.md
```


## 12. Key Findings and What I Learned

Working on this project helped me understand that building a machine learning model involves much more than simply selecting an algorithm and training it. There is still so much to learn so I will keep understanding the core and connections within the code. I learned that data quality has a major effect on the results. I also learned why it is important to compare different models instead of assuming that one model will always perform better than another. Although Gradient Boosting produced the best overall results in my comparison, its R² score showed that there is still more work that could be done to improve price predictions.

Another important part of this project was learning how AWS S3 and MLflow fit into a machine learning workflow. AWS S3 provided a place to store and retrieve the dataset, while MLflow helped me track experiments and manage the registered model.

Overall, this project gave me practical experience in taking a dataset from cloud storage, preparing it, training and evaluating models, tracking experiments and building an application around a registered machine learning pipeline.

---

## Project Summary

**Project:** StayWise – Airbnb Nightly Price Prediction  
**Github:** https://github.com/Mloju/3303-Learning-Field-.git 
**Dataset:** New York City Airbnb Open Data (2019)  
**Machine Learning Approach:** Regression  
**Best Overall Model:** Gradient Boosting Regressor  
**Experiment Tracking:** MLflow  
**Cloud Storage:** AWS S3  
**Application:** Streamlit


Important Note: If you experience any difficulty running the project on your end, I have included screenshots of the application and its outputs in the Documentation folder as evidence of the completed work.

The screenshots show the system's output, MLflow experiment runs and registered model. If further proof or clarification is needed, I would be happy to schedule a team meeting and share my screen to demonstrate how the end-to-end system works.

Thank you for your time and understanding.

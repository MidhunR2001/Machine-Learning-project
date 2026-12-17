# Machine-Learning-project
Used Car Price Prediction using Linear Regression Model

#websitelink
https://machine-learning-project-h9jxjt3c3wpxs2ygpeb3hy.streamlit.app

#collab link
https://colab.research.google.com/drive/1pqafNxaMhum0iMH6qMWRhb1NoxBz_avu


# Used Car Price Prediction Using Machine Learning

A machine learning project that predicts the selling price of a used car from its specifications and usage history, using Multiple Linear Regression.

## Abstract

The resale value of a used car depends on many factors, including brand, age, distance driven, fuel type, engine capacity, and ownership history. Sellers and buyers often find it hard to judge a fair price, which leads to over- or under-pricing. This project builds a model that predicts the selling price of a used car from its specifications.

The work uses the Car Details dataset (8,128 listings). After removing the `torque` column, dropping rows with missing values, and removing duplicates, **6,718 records** remained. A Multiple Linear Regression model was trained on **11 input features** and saved as `model.pkl` so it can be reused in an application.

**Keywords:** used car price prediction, regression, data preprocessing, scikit-learn, Python

## Objectives

- Clean and prepare a real-world used car dataset for modelling
- Convert text and categorical attributes into numeric features
- Train a regression model that predicts selling price
- Test the model on unseen data and predict the price of a new car
- Save the trained model for deployment in a web or desktop app

## Tools and Technologies

| Purpose | Tool |
|---|---|
| Language | Python 3 |
| Environment | Jupyter / Google Colab notebook |
| Data handling | pandas, NumPy |
| Modelling | scikit-learn (`LinearRegression`, `train_test_split`) |
| Model storage | pickle |

## Dataset

Source file: `Cardetails.csv` (originally 8,128 rows and 13 columns)

| Feature | Description | Type |
|---|---|---|
| name | Brand and model of the car | Text |
| year | Year of manufacture | Integer |
| selling_price | Price the car sold for (target) | Integer |
| km_driven | Distance driven | Integer |
| fuel | Diesel, Petrol, LPG, CNG | Categorical |
| seller_type | Individual, Dealer, Trustmark Dealer | Categorical |
| transmission | Manual or Automatic | Categorical |
| owner | First, Second, Third, Fourth & Above, Test Drive | Categorical |
| mileage | Fuel efficiency (e.g. "23.4 kmpl") | Text |
| engine | Engine capacity (e.g. "1248 CC") | Text |
| max_power | Maximum power (e.g. "74 bhp") | Text |
| seats | Number of seats | Float |
| torque | Engine torque (dropped) | Text |

The `torque` column was removed because it was stored in mixed units (Nm, kgm) and formats, which made reliable conversion difficult.

## Methodology

**Workflow:** Load data → Clean data → Convert text to numbers → Encode categories → Split train/test → Train model → Predict → Save model

### 1. Data Cleaning

| Step | Rows remaining |
|---|---|
| Original data | 8,128 |
| After dropping rows with missing values | 7,907 |
| After removing 1,189 duplicate rows | 6,718 |

The index was then reset so rows are numbered consecutively.

### 2. Feature Engineering

- **Brand extraction:** The `name` column held the full model description (e.g. "Maruti Swift Dzire VDI"). A helper function keeps only the first word, leaving 31 distinct brands.
- **Numeric extraction:** `mileage`, `engine`, and `max_power` had units attached. A helper function keeps the number before the space and converts it to a float; blank values become 0.

### 3. Encoding Categorical Variables

| Column | Encoding |
|---|---|
| name (brand) | 31 brands mapped to 1–31 (Maruti = 1, Skoda = 2, Honda = 3, Hyundai = 4, ...) |
| fuel | Diesel = 1, Petrol = 2, LPG = 3, CNG = 4 |
| seller_type | Individual = 1, Dealer = 2, Trustmark Dealer = 3 |
| transmission | Manual = 1, Automatic = 2 |
| owner | First = 1, Second = 2, Third = 3, Fourth & Above = 4, Test Drive = 5 |

### 4. Train–Test Split

The target `selling_price` was separated from the 11 input features: `name`, `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `seats`.

The data was split using `train_test_split` with `test_size=0.2`, giving about **5,374 training rows** and **1,344 test rows**.

### 5. Model

A Multiple Linear Regression model was chosen as a quick, interpretable baseline:

```
price = b0 + b1·x1 + b2·x2 + … + b11·x11
```

## Implementation Summary

1. Import libraries and load `Cardetails.csv` into a DataFrame
2. Drop `torque`, remove nulls and duplicates
3. Reduce `name` to brand and strip units from `mileage`, `engine`, `max_power`
4. Encode all categorical columns as integers
5. Split features and target, then split into train and test sets (80/20)
6. Create and fit `LinearRegression()`
7. Predict on the test set (1,344 predictions)
8. Predict for a new sample car
9. Save the model: `pickle.dump(model, open('model.pkl','wb'))`

## Results

The model produced predictions for all 1,344 test records. To demonstrate real use, a new car was entered:

| Brand | Year | KM driven | Fuel | Seller | Transmission | Owner | Mileage | Engine | Max power | Seats |
|---|---|---|---|---|---|---|---|---|---|---|
| Honda (3) | 2022 | 12,000 | Petrol (2) | Individual (1) | Manual (1) | Second (2) | 17.0 | 1497 | 118 | 7 |

**Predicted selling price: about 1,024,380**

The trained model is saved as `model.pkl` and can be loaded without retraining.

> **Note:** The notebook does not compute accuracy measures such as R², MAE, or RMSE, so no quantitative performance figure is reported.

## Usage

```python
import pickle

model = pickle.load(open('model.pkl', 'rb'))

# Order: brand, year, km_driven, fuel, seller_type, transmission,
#        owner, mileage, engine, max_power, seats
sample = [[3, 2022, 12000, 2, 1, 1, 2, 17.0, 1497, 118, 7]]
print(model.predict(sample))
```

## Limitations

- **No evaluation metrics:** Model quality on the test set has not been measured.
- **Brand encoding:** Brands are numbered 1–31, so the model treats brand as ordered. One-hot encoding would be more appropriate for brand, fuel, and seller type.
- **Possible negative predictions:** Linear regression is unbounded; one test prediction was about −18,345, which is not a valid price.
- **Extrapolation:** The sample car is from 2022, but training data only covers 1994–2020.
- **Truncated brand names:** Taking only the first word turns "Land Rover" into "Land" and ignores model and variant, which strongly affect price.
- **Skewed prices and outliers:** Prices range from tens of thousands to several million, and a linear model is sensitive to this.
- **Random split:** No random seed was set, so results change on each run.
- **Dropped information:** Removing `torque` discards a potentially useful feature.
- **Code warnings:** `replace(..., inplace=True)` on a single column triggers pandas FutureWarnings and will stop working in pandas 3.0.

## Future Scope

- Report R², MAE, and RMSE and add cross-validation
- Use one-hot encoding and scale numeric features
- Predict `log(price)` to reduce the effect of skewed prices
- Compare against Ridge/Lasso, Random Forest, Gradient Boosting, or XGBoost
- Engineer features such as car age (current year − year)
- Parse `torque` and keep model/variant information
- Deploy the model behind a web app (Flask, Streamlit) for user-entered car details

## Conclusion

This project shows a complete, end-to-end pipeline for predicting used car prices: cleaning a messy real-world dataset, converting text and categories into numeric features, training a linear regression model, and saving it for reuse. It works as a solid baseline and a clear learning example. Adding proper evaluation, better categorical encoding, and stronger models would make predictions more reliable and ready for real use.

## References

- Car Details dataset (`Cardetails.csv`)
- [scikit-learn documentation](https://scikit-learn.org/stable/): `LinearRegression`, `train_test_split`
- [pandas documentation](https://pandas.pydata.org/docs/): data cleaning and transformation

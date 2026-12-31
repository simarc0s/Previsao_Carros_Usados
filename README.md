# Used Car Price Prediction

Machine learning project that predicts used car prices, built for the Kaggle competition ["Preço de Carros Usados"](https://www.kaggle.com/t/b8065d79885b566b8ab33f73debb10e8) run at Universidade do Algarve.

The notebook and code comments are in Portuguese.

## Approach

**Preprocessing**

- Fills missing values and drops the top 1% of prices as outliers
- Groups rare categories (under 1%) into "Other"
- Selects numeric features by mutual information with the price
- Scales numeric columns and one-hot encodes categorical ones

**Models**

- Linear Regression, Random Forest and K-Nearest Neighbors
- Compared by RMSE with 3-fold cross-validation, with grid search for Random Forest and KNN

## Results

Random Forest was the best of the three (150 trees, maximum depth 10).

| Metric | Value |
|---|---|
| Cross-validated RMSE | 25,618 |
| Validation RMSE | 25,661 |
| Validation R² | 0.43 |

These numbers exclude the most expensive 1% of cars, so the error on the full Kaggle test set is higher.

## Structure

```text
notebooks/car_price_prediction.ipynb   # exploration, training and submission
scripts/preprocessing.py               # cleaning and feature preparation
scripts/train_model.py                 # models and grid search
scripts/evaluate.py                    # RMSE and R²
```

## Run it

1. Install the libraries:

   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

2. Download `train.csv` and `test.csv` from the Kaggle competition into a `data/` folder. The data is not in this repository.
3. Open the notebook from the `notebooks/` folder and run it.

## License

MIT

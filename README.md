# Pokémon Legendary Classification

Predicting whether a Pokémon is **Legendary** from its base stats and type, using exploratory data analysis, simple feature engineering and an interpretable Logistic Regression model.

The main lesson of this project is about **evaluation on imbalanced data**: only about 8% of Pokémon are Legendary, so accuracy alone is misleading. The model ranks Pokémon very well (ROC-AUC 0.98), but at the default 0.5 threshold it finds only 7 of the 20 Legendary Pokémon in the test set.

## Dataset

- **Source:** Kaggle Pokémon dataset, Generations 1–6
- **Size:** 800 Pokémon, 13 columns
- **Target:** `Legendary` (65 Legendary, 8.1%; 735 non-Legendary, 91.9%)
- **Features:** Type 1, Type 2, Total, HP, Attack, Defense, Sp. Atk, Sp. Def, Speed, Generation

## Approach

1. **Cleaning:** single-type Pokémon have no `Type 2`, so it is filled with `Type 1`.
2. **Feature engineering:**
   - `Dual Type`: 1 if the Pokémon has two different types
   - `Mega`: 1 if the Pokémon is a Mega Evolution (Meganium and Yanmega are excluded because "Mega" is part of their normal name)
3. **Encoding and scaling:** types are label-encoded; all features are scaled to [0, 1] with `MinMaxScaler`, fitted on the training set only.
4. **Split:** 70/30 train/test split (`random_state=23`), giving 240 test Pokémon, 20 of them Legendary.
5. **Model:** Logistic Regression, chosen because its coefficients are easy to explain.

## Exploratory Analysis

- Legendary Pokémon have higher base stats in every category. The gap is largest in **Total**, **Sp. Atk** and **Sp. Def**.
- **Total** has the strongest correlation with Legendary status (0.50).
- Total is the sum of the six individual stats, so it is highly correlated with them (multicollinearity).
- Type 1 and Type 2 have weak correlation with Legendary status.
- The stat distributions of the two classes overlap, so perfect separation is not expected.

## Results

Test set: 240 Pokémon (220 non-Legendary, 20 Legendary).

| Metric | Value |
|---|---|
| Accuracy | 94.17% |
| Baseline accuracy (always predict "non-Legendary") | 91.67% |
| ROC-AUC | 0.984 |
| Legendary precision | 0.875 (7 of 8 predicted Legendary were correct) |
| Legendary recall | 0.35 (7 of 20 Legendary were found) |
| Legendary F1 | 0.50 |

**Confusion matrix**

| | Predicted non-Legendary | Predicted Legendary |
|---|---|---|
| **Actual non-Legendary** | 219 | 1 |
| **Actual Legendary** | 13 | 7 |

### How to read these results

- **Accuracy looks high, but the baseline is already 91.67%.** The model only adds about 2.5 percentage points over always guessing the majority class.
- **The model ranks well but is too cautious at the 0.5 threshold.** A ROC-AUC of 0.98 means Legendary Pokémon almost always get higher scores than non-Legendary ones. However, few of them reach 0.5, so most are labelled non-Legendary.
- **Example:** a Dragon/Psychic Pokémon with Total 700 and Sp. Atk 160 gets only a 35.4% probability, so the model predicts "non-Legendary" even though its stats look Legendary.

### What drives the prediction

Logistic Regression coefficients on scaled features:

| Feature | Coefficient |
|---|---|
| Total | +3.89 |
| Sp. Atk | +2.70 |
| Speed | +2.11 |
| Attack | +2.10 |
| Sp. Def | +2.02 |
| Defense | +1.76 |
| HP | +1.13 |
| Generation | +0.66 |
| Type 2 | +0.16 |
| Type 1 | −0.02 |
| Dual Type | −0.19 |
| Mega | −1.79 |

- Higher stats, especially Total, Sp. Atk and Speed, push the prediction toward Legendary.
- `Mega` has a strong **negative** coefficient. Mega Evolutions have very high stats but are usually not Legendary, so the model learns to discount their stats.
- Because Total and the individual stats are highly correlated, the individual coefficients should be read as a group, not one by one.

## Next Steps

- **Tune the decision threshold** (for example from the ROC or precision-recall curve) to find more Legendary Pokémon at an acceptable number of false positives.
- Use a **stratified** train/test split and **cross-validation**, since the test set has only 20 Legendary Pokémon.
- Try `class_weight="balanced"` to make the model pay more attention to the minority class.
- Remove `Total` or the individual stats to reduce multicollinearity and make the coefficients easier to interpret.
- One-hot encode the types instead of label encoding, since types have no natural order.

## How to Run

```bash
git clone https://github.com/tbplong/PokemonClassification.git
cd PokemonClassification
pip install -r requirements.txt
jupyter notebook PokemonClassification.ipynb
```

The notebook was first written in Google Colab and reads `sample_data/Pokemon.csv`. When running locally, change the path to `Pokemon.csv`.

## Project Structure

```
PokemonClassification/
├── PokemonClassification.ipynb   # Analysis, modelling and evaluation
├── Pokemon.csv                   # Dataset
├── requirements.txt              # Python dependencies
└── README.md
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn

## Acknowledgments

- Dataset: Kaggle Pokémon dataset
- Pokémon and all related names are © Nintendo, Game Freak and The Pokémon Company.

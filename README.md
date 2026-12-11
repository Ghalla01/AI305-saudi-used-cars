# AI305 Project - Saudi Arabia Used Cars

Price prediction (regression) and Gear_Type / Origin prediction (classification) on the
Saudi Arabia Used Cars dataset (syarah.com, Kaggle: `turkibintalib/saudi-arabia-used-cars-dataset`),
plus a Dockerized Flask API for the best models.

## Files
| File | What it does |
|---|---|
| `utils.py` | loading, cleaning, preprocessing pipeline, `BalancedMLP` (MLP with oversampling inside `fit`) |
| `task1_eda.py` | Task 1 - data exploration, cleaning, 80/20 train/test split, figures |
| `task2_regression.py` | Task 2 - 5 regression models + Grid Search, saves `models/best_regression.pkl` |
| `task3_classification.py` | Task 3 - 5 classifiers + Grid Search for Gear_Type and Origin, saves `models/best_classification_*.pkl` |
| `app.py` | Task 4 - Flask app with `/predict_price` and `/predict_gear_type` |
| `test_api.py`, `price.json`, `gear.json` | example requests to test the two endpoints |
| `models/` | the final trained models (pipelines with preprocessing inside) |
| `results/` | result tables (CSV) produced by the scripts |
| `figures/` | plots produced by the scripts |

`data/raw.csv` is the raw English file of the dataset, `UsedCarsSA_Unclean_EN.csv` (8,248 rows, 15 columns). If it is missing, `utils.load_data()` downloads it with `kagglehub`.

## Run the experiments (Python 3.13)
Create and activate a virtual environment first (as in Lab 11):
```
python -m venv yourname_env
yourname_env\Scripts\activate          # Windows
source yourname_env/bin/activate       # Linux / macOS
```
Then:
```
pip install -r requirements.txt
python task1_eda.py
python task2_regression.py
python task3_classification.py
```
The best model of each task is chosen by its **cross-validation score on the training set**;
the test set is only used for the final numbers.

## Git
`.gitignore` excludes the virtual environment and the generated train/test files.
The dataset (`data/raw.csv`) and the final models (`models/*.pkl`) ARE committed,
because the project asks for the final models in the repository.
```
git init
git add .
git commit -m "AI305 project: EDA, regression, classification, Flask + Docker"
git ls-files
```

## Docker (Task 4)
```
docker build -t saudi-cars .
docker run -d --name cars -p 5000:5000 saudi-cars

python test_api.py                 # calls both endpoints

# or with curl (Linux / macOS / Git Bash)
curl -X POST http://localhost:5000/predict_price -H "Content-Type: application/json" -d @price.json
curl -X POST http://localhost:5000/predict_gear_type -H "Content-Type: application/json" -d @gear.json

docker logs cars
docker stop cars && docker rm cars
```
On Windows PowerShell use `curl.exe` instead of `curl`.

### Endpoints
* `POST /predict_price` - fields: Year, Engine_Size, Mileage, Type, Region, Make, Gear_Type, Origin, Options, Color, Fuel_Type -> `{"predicted_price_SAR": ...}`
* `POST /predict_gear_type` - fields: Year, Engine_Size, Mileage, Price, Type, Region, Make, Origin, Options, Color, Fuel_Type, Negotiable -> `{"predicted_gear_type": "Automatic" | "Manual"}`

Every field must be present. Engine_Size, Origin, Options, Gear_Type and Price may be `null` (they also have missing values in the data and the pipeline fills them). A missing field or a body that is not JSON returns HTTP 400 with an error message.

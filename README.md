# big-data-project

Add .env file with GEMINI_API_KEY from Google AI Studio

Add service-account.json file from Google Cloud Console

### Run the project

#### Install dependencies

```bash
poetry install
```

#### Query GDELT with Gemini

```bash
poetry run python -m big_data_project.query_gdelt
```

#### ML prediction for oil prices

```bash
poetry run python -m big_data_project.ml.data_extraction
poetry run python -m big_data_project.ml.preprocess
poetry run python -m big_data_project.ml.train
poetry run python -m big_data_project.ml.predict
```

#### Jupyter notebook

```bash
poetry run python -m ipykernel install --user --name=gdelt
jupyter notebook
```

Remember to select the right kernel in the Jupyter notebook

### Getting Data

Here is the data used in the current demo:

https://www.kaggle.com/datasets/parasharmanas/movie-recommendation-system?resource=download

#### Option 1: Manual
To use this dataset, first download the ZIP file from the Kaggle link above. Extract its contents and save the files in a folder named `downloaded_data` within your project directory. 


#### Option 2: via CLI.
Alternately, you can do this using the following commands:

```bash
# Download the dataset (requires Kaggle CLI)
kaggle datasets download -d parasharmanas/movie-recommendation-system

# Create the target folder if not present
mkdir -p downloaded_data

# Extract the ZIP file into the folder
unzip movie-recommendation-system.zip -d downloaded_data
```




### Running the Data Preprocessing Notebook:

Run the `notebooks/01_read_process_data.ipynb` notebook to process the data into the required databases and vector stores.

In this demo, we are using very simple databases viz. TinyDB and a simplistic vector store viz. FAISS to buid the solution.

In production settings, more powerful and feature rich vector databases should be used.


### Running the Front End App.

Run the following streamlit app.
```
streamlit run src/webapp.py -- "../databases/movies_feature_index.faiss" "../databases/movies_db.json"
```

A webpage should open up automatically. Choose a few movies from the dropdown to get recommendations.
import streamlit as st
from vector_store import MovieRecommenderDatabase
import sys

# Read in the FAISS index and TinyDB database parameters from command line arguments

if len(sys.argv) < 3:
    st.error("Please provide FAISS index and TinyDB database paths as command line arguments.")
    st.stop()

faiss_index_path = sys.argv[1]
tinydb_path = sys.argv[2]

# Load the recommender database
db = MovieRecommenderDatabase(faiss_index_path, tinydb_path)

# Sample suggestions for the dropdown
all_movies = db.movie_database.all_movie_titles

# Create a list of movie titles for the dropdown
all_movies_id = db.movie_database.all_movie_title_id_dict


st.header("Simple Movie Recommender Webapp")

selected_movies = st.multiselect(
    "Choose movies you like:",
    all_movies
)

if st.button("Submit"):
    st.success(f"You selected: {selected_movies}")
    
    if selected_movies:
        selected_movies_ids = [all_movies_id[movie] for movie in selected_movies]

        recommendations = db.get_similar_movies(selected_movies_ids)

        st.write("Recommended Movies:")
        for movie in recommendations:
            container = st.container(border=True)
            container.write("Movie ID: {}".format(movie["movieId"]))
            container.write("Title: {}".format(movie["title"]))
            container.write("Genres: {}".format(movie["genres"]))
    else:
        st.warning("Please select at least one movie to get recommendations.")
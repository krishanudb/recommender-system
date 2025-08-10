from tinydb import TinyDB, where
import faiss
import numpy as np


class MovieDatabase:
    """A class to manage a movie database using TinyDB.
    This class allows for storing and retrieving movie data, including original data and feature data.
    It is designed to work with a TinyDB database for original data storage.
    
    The TinyDB database contains original data descriptions, while the feature data is stored separately.
    Original data is further divided into two tables: 
        1. original data - contains the index, movieId, title, and genres. 
        2. feature data - contains the one-hot encoded features for each movie.
    """
    
    def __init__(self, database_location, feature_table_name='features', movie_table_name='movies'):
        self.database = TinyDB(database_location)
        self.feature_table = self.database.table(feature_table_name)
        self.movie_table = self.database.table(movie_table_name)
    

    
    @property
    def all_movie_titles(self):
        """Retrieves all movie titles from the TinyDB database.
        
        Returns:
            list: A list of movie titles.
        """
        return [movie['title'] for movie in self.movie_table.all()]

    @property
    def all_movie_title_id_dict(self):
        """Retrieves a dictionary mapping movie titles to their corresponding movie IDs.
        
        Returns:
            dict: A dictionary where keys are movie titles and values are their corresponding movie IDs.
        """
        return {movie['title']: movie['movieId'] for movie in self.movie_table.all()}

    def get_movie_data(self, movie_id: int):
        """Retrieves the original data for a given movie ID from the TinyDB database.
        Args:
            movie_id (int): The ID of the movie to retrieve.
        Returns:
            dict: A dictionary containing the movie's original data, including index, movieId, title, and genres.
        """
        return self.movie_table.get(where('movieId') == movie_id)
    
    def get_movies_data(self, movie_ids: list):
        """Retrieves the original data for a list of movie IDs from the TinyDB database.
        
        Args:
            movie_ids (list): A list of movie IDs to retrieve original data for.
        
        Returns:
            list: A list of dictionaries containing the original data for each movie.
        """
        if not isinstance(movie_ids, list):
            raise ValueError("movie_ids must be a list")
        
        movies_data = self.movie_table.search(where('movieId').one_of(movie_ids))

        results = {}

        for movie in movies_data:
            movie_id = movie['movieId']
            index = movie['index']
            title = movie['title']
            genres = movie['genres']
            results.update({movie_id: {
                'index': index,
                'movieId': movie_id,
                'title': title,
                'genres': genres
            }})

        return [results.get(movie_id, None) for movie_id in movie_ids]
    
    def get_movie_feature(self, movie_id: int):
        """Retrieves the feature data for a given movie ID from the TinyDB database.
        
        Args:
            movie_id (int): The ID of the movie to retrieve.
        
        Returns:
            dict: A dictionary containing the movie's feature data.
        """
        return self.feature_table.get(where('movieId') == movie_id)["features"]
    
    def get_movies_features(self, movie_ids: list):
        """Retrieves the feature data for a list of movie IDs from the TinyDB database.
        
        Args:
            movie_ids (list): A list of movie IDs to retrieve features for.
        
        Returns:
            dict: A dictionary where keys are movie IDs and values are their corresponding feature data.
        """
        if not isinstance(movie_ids, list):
            raise ValueError("movie_ids must be a list")
        
        movie_features = self.feature_table.search(where('movieId').one_of(movie_ids))

        results_temp = {}

        for movie in movie_features:
            movie_id = movie['movieId']
            features = movie['features']
            results_temp.update({movie_id: features})

        result_features = []

        for movie_id in movie_ids:
            result_features.append(results_temp.get(movie_id, None))

        return result_features

    def get_movie_id_from_index(self, index: int):
        """Retrieves the movie ID for a given index from the TinyDB database.
        
        Args:
            index (int): The index of the movie to retrieve.
        
        Returns:
            int: The movie ID corresponding to the given index.
        """
        return self.movie_table.get(where('index') == index)['movieId']
    

    def get_movie_ids_from_indexes(self, indexes: list[int]):
        """Retrieves the movie ID for a given index from the TinyDB database.
        
        Args:
            indexes (int): The indexes of the movies to retrieve.
        
        Returns:
            list(int): The movie IDs corresponding to the given index.
        """

        movie_index_ids = self.movie_table.search(where('index').one_of(indexes))

        results = {}

        for movie in movie_index_ids:
            index = movie['index']
            movie_id = movie['movieId']
            results.update({index: movie_id})

        return [results.get(index, None) for index in indexes]

class MovieRecommenderDatabase:
    """A class to manage a movie recommender systems database using TinyDB and FAISS.
    
    This class allows for storing and retrieving movie data, including original data and feature data.
    It is designed to work with a TinyDB database for original data storage and a FAISS index for vector search.
    
    The TinyDB database contains original data descriptions, while the feature data is stored separately.
    Original data is further divided into two tables: 
        1. original data - contains the index, movieId, title, and genres. 
        2. feature data - contains the one-hot encoded features for each movie.
    """
    
    def __init__(self, index_location, 
                 database_location='databases/movies.json', 
                 feature_table_name='features', 
                 movie_table_name='movies',
                 candidate_k=100,
                 final_k=10):
        self.vector_store = VectorStore(index_location)
        self.movie_database = MovieDatabase(database_location, feature_table_name, movie_table_name)
        self.candidate_k = candidate_k  # Number of candidates to retrieve
        self.final_k = final_k  # Number of final results to return

    def retrieve(self, query_vector):
        """Searches for similar vectors in the FAISS index based on a query vector.
        
        Args:
            query_vector (numpy.ndarray): The vector to search for in the index.
        
        Returns:
            tuple: A tuple containing the distances and indices of the nearest neighbors found in the index.
        """
        return self.vector_store.retrieve(query_vector, k=self.candidate_k)
    

    def rerank(self, indices, query_vector):  
        """Re-ranks the retrieved results based on the cosine similarity among the query and candidates.
        
        Args:
            indices (list): A list of indices of the retrieved features.
            query_vector (np.array): A np.array containing the query vector.
        
        Returns:
            list: A list of re-ranked indices.
        """
        # Placeholder for re-ranking logic
        # This could be based on additional criteria or a scoring function

        indices = indices.tolist()  # Convert to list if not already

        candidate_movie_ids = self.movie_database.get_movie_ids_from_indexes(indices)

        candidate_features = self.movie_database.get_movies_features(candidate_movie_ids)

        candidate_vectors = np.array(candidate_features).astype(np.float32)
        
        # Calculate cosine similarity

        similarities = np.matmul(candidate_vectors, query_vector.T) #/ (np.linalg.norm(candidate_vectors, axis=1) * np.linalg.norm(query_vector))

        similarities = similarities.reshape(-1)

        # Get indices of sorted similarities
        sorted_indices = np.argsort(-similarities)  # Sort in descending order

        reranked_indices = np.array(indices)[sorted_indices]

        return reranked_indices[: self.final_k].tolist()  # Return top k indices
    

    def get_similar_movies(self, movies_list: list):
        """Retrieves similar movies based on a list of movie IDs.
        
        Args:
            movies_list (list): A list of movie IDs to search for similar movies.
        
        Returns:
            list: A list of dictionaries containing the original data for each similar movie.
        """
        if not isinstance(movies_list, list):
            raise ValueError("movies_list must be a list")
        
        results = []

        combined_feature_data = self.movie_database.get_movies_features(movies_list)

        combined_query_vector = np.array(combined_feature_data).sum(axis = 0).astype(np.float32).reshape(1, -1)

        distances, indices = self.retrieve(combined_query_vector)

        reranked_indices = self.rerank(indices[0], combined_query_vector)[:self.final_k]

        reranked_movie_ids = self.movie_database.get_movie_ids_from_indexes(reranked_indices)

        # Retrieve original data for the reranked movie IDs

        results = self.movie_database.get_movies_data(reranked_movie_ids)
        
        return results

class VectorStore:
    """A class to manage a vector store using FAISS for efficient similarity search.
    
    """
    def __init__(self, index_location):
        """
        Initializes the VectorStore with a FAISS index and original database.
        
        Args:
            index: A FAISS index for vector search. This should be a trained FAISS index location.
            database: The original database containing the data description. This should be a TinyDB location. 
        """
        self.index_location = index_location
        self.index = faiss.read_index(self.index_location)

    def retrieve(self, query_vector, k = 100):
        """Searches for similar vectors in the FAISS index based on a query vector.
        Args:
            query_vector (numpy.ndarray): The vector to search for in the index.
        Returns:
            tuple: A tuple containing the distances and indices of the nearest neighbors found in the index.
        """
        if not isinstance(query_vector, np.ndarray):
            raise ValueError("query_vector must be a numpy array")
        
        return self.index.search(query_vector, k)



# producer_tmdb_all.py
import requests
from kafka import KafkaProducer
import json
import time

# --- Config Kafka ---
producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)
topic = 'movie-reviews'
API_KEY = '8c6e215fd08d2ce11b83b7762749b724'  

TMDB_ENDPOINTS = [
    f"https://api.themoviedb.org/3/movie/now_playing?api_key={API_KEY}&language=en-US&page=1",
    f"https://api.themoviedb.org/3/movie/popular?api_key={API_KEY}&language=en-US&page=1",
    f"https://api.themoviedb.org/3/movie/top_rated?api_key={API_KEY}&language=en-US&page=1",
    f"https://api.themoviedb.org/3/movie/upcoming?api_key={API_KEY}&language=en-US&page=1"
]

TMDB_REVIEW_URL = "https://api.themoviedb.org/3/movie/{}/reviews?api_key={}"

# --- Boucle pour récupérer les films et leurs reviews ---
while True:
    for endpoint in TMDB_ENDPOINTS:
        response = requests.get(endpoint)
        if response.status_code == 200:
            movies = response.json().get("results", [])
            # Limite le nombre de films pour ne pas surcharger le flux
            for movie in movies[:20]:
                print("movie: ", movie)
                movie_id = movie['id']
                movie_title = movie['title']
                review_url = TMDB_REVIEW_URL.format(movie_id, API_KEY)
                review_response = requests.get(review_url)
                if review_response.status_code == 200:
                    reviews = review_response.json().get("results", [])
                    print(len(reviews), " reviews found for ", movie_title)
                    print("###############################")
                    for review in reviews:
                        print(review)
                        review["movie_id"] = movie_id
                        review["movie_title"] = movie_title
                        review["timestamp"] = time.time()
                        producer.send(topic, review)
                        print(f"Sent review by {review['author']} for movie '{movie_title}'")
                else:
                    print(f"Erreur TMDB reviews: {review_response.status_code} pour {movie_title}")
        else:
            print(f"Erreur TMDB endpoint: {response.status_code} pour {endpoint}")

    producer.flush()
    time.sleep(60)
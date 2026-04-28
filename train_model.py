import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv('book_dataset.csv')

# Create user-item matrix
user_item_matrix = df.pivot_table(index='user_id', columns='book_title', values='rating').fillna(0)

# Compute similarity
similarity = cosine_similarity(user_item_matrix)

# Recommend function
def recommend_books(user_id, top_n=2):
    user_index = user_id - 1
    sim_scores = list(enumerate(similarity[user_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    similar_users = [i[0] for i in sim_scores[1:top_n+1]]

    recommended_books = set()
    for user in similar_users:
        books = user_item_matrix.iloc[user]
        recommended_books.update(books[books > 0].index)

    return list(recommended_books)

# Example
print("Recommendations for User 1:", recommend_books(1))

# AI-Powered Smart Tourism Recommender (with real Indian dataset)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# STEP 1: Load dataset
file_path = r"C:\Users\Prabhakar\Desktop\aiml\Expanded_Indian_Travel_Dataset.csv"

data = pd.read_csv(file_path)

print("✅ Data loaded successfully!\n")
print(data.head())

# STEP 2: Combine useful text columns
data['description'] = (
    data['Destination Name'].astype(str) + " " +
    data['State'].astype(str) + " " +
    data['Region'].astype(str) + " " +
    data['Category'].astype(str) + " " +
    data['Popular Attraction'].astype(str)
)

# STEP 3: Convert text to TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(data['description'])

# STEP 4: Compute cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# STEP 5: Recommendation function
def recommend_place(destination_name, n=5):
    if destination_name not in data['Destination Name'].values:
        print("\n⚠️ Destination not found in dataset. Try typing one from the list below:")
        print(data['Destination Name'].unique()[:10])
        return
    idx = data[data['Destination Name'] == destination_name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    place_indices = [i[0] for i in sim_scores]

    print(f"\n🌍 Recommended destinations similar to '{destination_name}':\n")
    for i in place_indices:
        print(f"🏖️ {data['Destination Name'].iloc[i]} ({data['State'].iloc[i]}) - {data['Category'].iloc[i]}")

# STEP 6: User input
print("\nHere are a few destinations you can try:")
print(data['Destination Name'].head(10).to_string(index=False))

user_input = input("\nEnter a destination name you like: ")
recommend_place(user_input)

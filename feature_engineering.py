import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Load data
orders = pd.read_csv('orders.csv')
users = pd.read_csv('users.csv')
restaurants = pd.read_csv('restaurants.csv')
items = pd.read_csv('items.csv')

# Example: item embeddings with Sentence-BERT
model = SentenceTransformer('all-MiniLM-L6-v2')
items['description'] = items['name'] + ' ' + items['category']
items['embedding'] = items['description'].apply(lambda x: model.encode(x).tolist())

# Save items with embeddings
items.to_csv('items_with_embeddings.csv', index=False)

# Example: compute co-occurrence matrix for item-based CF
from collections import defaultdict
cooc = defaultdict(lambda: defaultdict(int))
for order in orders.itertuples():
    item_list = eval(order.items)  # if stored as string list
    for i in item_list:
        for j in item_list:
            if i != j:
                cooc[i][j] += 1

# Save as sparse matrix (e.g., pickle)
import pickle
with open('cooc.pkl', 'wb') as f:
    pickle.dump(cooc, f)
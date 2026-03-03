import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

num_users = 10000
num_restaurants = 500
num_items = 5000
num_orders = 200000

# Users
users = pd.DataFrame({
    'user_id': range(1, num_users+1),
    'city': np.random.choice(['Mumbai', 'Delhi', 'Bengaluru'], num_users),
    'join_date': pd.date_range('2023-01-01', periods=num_users, freq='h').astype(str),
    'segment': np.random.choice(['new', 'occasional', 'frequent', 'premium'], num_users, p=[0.2, 0.4, 0.3, 0.1])
})

# Restaurants
restaurants = pd.DataFrame({
    'restaurant_id': range(1, num_restaurants+1),
    'city': np.random.choice(['Mumbai', 'Delhi', 'Bengaluru'], num_restaurants),
    'cuisine': np.random.choice(['North Indian', 'South Indian', 'Chinese', 'Fast Food', 'Beverages'], num_restaurants),
    'price_tier': np.random.choice(['budget', 'mid', 'premium'], num_restaurants, p=[0.5, 0.3, 0.2]),
    'chain': np.random.choice([0, 1], num_restaurants, p=[0.7, 0.3])
})

# Items
items = []
for r in restaurants.itertuples():
    num_items_rest = np.random.randint(10, 30)
    for i in range(num_items_rest):
        items.append({
            'item_id': len(items)+1,
            'restaurant_id': r.restaurant_id,
            'name': f'Item_{len(items)+1}',
            'category': np.random.choice(['Main', 'Side', 'Beverage', 'Dessert']),
            'price': np.random.choice([50, 100, 150, 200, 250], p=[0.2,0.3,0.3,0.1,0.1]),
            'veg': np.random.choice([0,1], p=[0.3,0.7])
        })
items = pd.DataFrame(items)

# Orders
orders = []
for _ in range(num_orders):
    user = np.random.choice(users.user_id)
    restaurant = np.random.choice(restaurants.restaurant_id)
    timestamp = datetime(2023,1,1) + timedelta(minutes=np.random.randint(0, 365*24*60))
    cart_items = []
    num_items_in_cart = np.random.randint(1, 6)
    for _ in range(num_items_in_cart):
        item = items[items.restaurant_id==restaurant].sample(1).iloc[0]
        cart_items.append(item.item_id)
    orders.append({
        'order_id': len(orders)+1,
        'user_id': user,
        'restaurant_id': restaurant,
        'timestamp': timestamp,
        'items': cart_items,
        'total': items[items.item_id.isin(cart_items)].price.sum()
    })
orders = pd.DataFrame(orders)

# Save
orders.to_csv('orders.csv', index=False)
users.to_csv('users.csv', index=False)
restaurants.to_csv('restaurants.csv', index=False)
items.to_csv('items.csv', index=False)
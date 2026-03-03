# CSAO Rail Recommendation System

Solution for Zomato's Cart Add-On Recommendation problem.

## Contents

- `data_generation.py`: Synthetic data generation
- `feature_engineering.py`: Feature computation (embeddings, co-occurrence)
- `model.py`: Transformer-based ranking model
- `requirements.txt`: Dependencies

## System Design

Two-stage retrieval + ranking with <300ms latency. Uses Redis for feature store.

## Evaluation

Offline: NDCG@8, Precision@8. Online A/B test plan in solution PDF.

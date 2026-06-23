# City Similarity Project

This project analyzes the similarity between different cities based on the price indices of various product categories (e.g., Food Staples, Meat & Dairy, Utilities, etc.) using Graph Theory.

## Project Structure

- `src/main.py`: The main Python script that processes the data, calculates similarities, and generates output graphs and charts.
- `data/raw_data.xlsx`: The raw dataset containing price indices for products across various cities and dates.
- `docs/`: Contains the project report and presentation slides detailing the methodology, algorithms, and findings.
- `CitySimilarity_outputs/`: Contains the generated outputs including heatmaps, similarity graphs, Hasse diagrams, and CSV reports.

## Methodology

The script performs the following steps:
1. **Data Preprocessing**: Maps raw products to broader categories and calculates price indices using z-scores.
2. **Similarity Matrices**: Computes cosine similarity between cities for each category based on temporal price changes.
3. **Graph Construction**: Constructs thresholded similarity graphs where nodes represent cities and edges represent a high degree of similarity.
4. **Centrality & Weighting**: Calculates multiple centrality metrics (degree, closeness, betweenness, eigenvector) for each city and applies different weighting schemes (Equal, Correlation-based, Entropy-based) to aggregate a final similarity score.
5. **Visualization**: Generates network graphs, heatmaps, and temporal Hasse diagrams to visualize the relationships.

## How to Run Locally

### Prerequisites

Ensure you have Python installed, along with the required libraries:
```bash
pip install pandas numpy networkx matplotlib seaborn scikit-learn openpyxl
```

### Execution

Run the main script from the root directory:
```bash
python src/main.py
```

The script will read the raw data from `data/raw_data.xlsx` and generate the updated charts, graphs, and CSV files in the `CitySimilarity_outputs/` directory.

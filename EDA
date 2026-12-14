# Exploring Airbnb Market Trends in New York City

**What drives the nightly price of an Airbnb listing in New York City, and can we predict a fair price for a new listing?**

**Author:** Razan Majar · [🌐 Project website](https://rmajar.github.io/airbnb-nyc-market-trends/) · [📓 Notebook](notebooks/airbnb_market_trends.ipynb)

**Skills:** data cleaning · merging data from multiple formats · exploratory data analysis · data visualisation · feature engineering · NLP (TF-IDF) · regression · cross-validation · k-means clustering

**Tools:** Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Chart.js · GitHub Pages

---

## 1. Executive summary

New York City is one of Airbnb's largest markets. Hosts need to price competitively, investors need to know where returns are highest, and housing analysts need to understand where short-term rentals are concentrated.

**The key data science challenge:** using a sample of 25,209 NYC listings from 2019, find out **what drives nightly price**, and build a model that **predicts a fair price for a new listing** using only information a host knows before listing (location, room type and listing title).

**Key findings**

* **Location and room type are the biggest price drivers.** Manhattan's median price (\$149) is **57% higher** than Brooklyn's (\$95), and an **entire home costs about twice as much as a private room** in every borough.
* **The listing title adds real predictive power.** Words that signal size ("3br", "duplex", "townhouse") or quality ("luxury", "stunning") go with higher prices.
* **A Ridge regression model predicts price with a typical error of \$42 a night** (R² = 0.65 on log price; 5-fold cross-validated R² 0.66 ± 0.01). That's **40% better than a simple baseline**, and as good as a more complex random forest model.
* **K-means clustering groups neighbourhoods into four market segments:** Premium core, High-volume hubs, Value: high turnover and Value: slower turnover.

---

## 2. Data: sources and preparation

### Source

The data comes from the DataCamp project [Exploring Airbnb Market Trends](https://app.datacamp.com/learn/projects/exploring-airbnb-market-trends), which is based on the public [Inside Airbnb](http://insideairbnb.com/) dataset. It covers **25,209 listings** whose most recent review was between **1 January and 9 July 2019**, and it comes as three files in three different formats:

| File | Format | Columns |
|---|---|---|
| [`airbnb_price.csv`](data/raw/airbnb_price.csv) | CSV | `listing_id`, `price` (text such as "225 dollars"), `nbhood_full` ("Borough, Neighbourhood") |
| [`airbnb_room_type.xlsx`](data/raw/airbnb_room_type.xlsx) | Excel | `listing_id`, `description` (listing title), `room_type` |
| [`airbnb_last_review.tsv`](data/raw/airbnb_last_review.tsv) | Tab-separated | `listing_id`, `host_name`, `last_review` (text date such as "May 21 2019") |

### Data quality issues and how I handled them

| Issue | Fix |
|---|---|
| `price` stored as text ("225 dollars") | Removed " dollars" and converted to a number |
| Borough and neighbourhood combined in one column | Split into `borough` and `neighbourhood` |
| `room_type` had **9 spellings of 3 categories** ("Private room", "private room", "PRIVATE ROOM", …) | Standardised the capitalisation, giving 3 categories |
| `last_review` stored as text | Converted to dates |
| 10 missing titles, 8 missing host names | Filled with blank text or "Unknown" |
| 7 listings priced at **\$0** | Removed (almost certainly data errors) |
| 54 listings priced **over \$1,000** (max \$7,500) | Kept for the descriptive analysis but excluded from modelling |

The three tables were merged on `listing_id`; all 25,209 IDs match. I added these engineered features:

* **days since last review**, as a measure of how active a listing is
* **title length**
* **title keyword flags**

The clean data is saved in [`data/processed/`](data/processed).

---

## 3. Analysis

The full analysis, with code and commentary, is in the [**notebook**](notebooks/airbnb_market_trends.ipynb).

### 3.1 Market snapshot: the DataCamp questions

| first_reviewed | last_reviewed | nb_private_rooms | avg_price |
|---|---|---|---|
| 2019-01-01 | 2019-07-09 | 11,356 | \$141.78 |

### 3.2 Prices are heavily skewed

Most listings cost \$50–\$200 a night, but a long tail pulls the mean (\$142) well above the median (\$105). On a log scale the distribution is roughly normal, so the model predicts **log(price)**.

![Price distribution](images/01_price_distribution.png)

### 3.3 Location

Brooklyn and Manhattan together have **83% of listings**. Manhattan is by far the most expensive borough.

![Borough overview](images/02_borough_overview.png)

All 12 of the most expensive neighbourhoods (with at least 50 listings) are in Manhattan, led by **Tribeca at \$305**. All 12 of the cheapest are in Queens and Brooklyn; **Corona** is lowest at **\$40**.

![Neighbourhoods](images/04_neighbourhoods.png)

### 3.4 Room type

In every borough, an entire home costs about **twice** as much as a private room. Manhattan has the highest share of entire homes (60%). In Queens and the Bronx, more than 60% of listings are private or shared rooms.

![Room type](images/03_room_type.png)

### 3.5 Review activity

Most listings were reviewed in May to July 2019 (12,596 in June alone), so the dataset is dominated by active listings. Recency has only a weak link to price.

![Review recency](images/05_review_recency.png)

### 3.6 Words in the listing title

Titles containing "penthouse" (+88%), "luxury" (+84%), "townhouse" (+70%) or "loft" (+59%) have much higher median prices. Titles containing "room", "shared" or "private" have much lower ones.

![Title keywords](images/06_title_keywords.png)

---

## 4. Modelling

### 4.1 Supervised learning: predicting price

* **Target:** log(price), for listings priced from \$1 to \$1,000 (25,148 listings)
* **Features:** borough, neighbourhood, room type, title (TF-IDF of single words and two-word phrases), title length, days since last review
* **Validation:** 80/20 train/test split, plus 5-fold cross-validation

| Model | MAE (\$ per night) | Median abs. error (\$) | R² (log price) |
|---|---|---|---|
| Baseline (always predict the median) | 69.9 | 45.5 | −0.01 |
| Ridge: location + room type | 46.9 | 24.1 | 0.59 |
| **Ridge: + title text** ✅ | **41.8** | **22.7** | **0.65** |
| Random forest: + title text | 41.9 | 21.2 | 0.65 |

The random forest gives no meaningful improvement over Ridge, so I chose the **simpler, faster and more interpretable Ridge model**. Its weakness: it overestimates very cheap listings and underestimates very expensive ones, because the data has no information on size, amenities or quality.

![Model performance](images/07_model_performance.png)

**What the model learns:** holding location and title constant, a **private room is 48% cheaper** than an entire home and a **shared room 63% cheaper**. Title words that signal size and quality push the price up. "Studio" has a positive effect in the simple comparison in Section 3.6, but a *negative* one here: once room type is held constant, a studio is a small entire home. This shows why a multivariable model gives a more reliable picture than one-at-a-time comparisons.

![Price drivers](images/08_price_drivers.png)

### 4.2 Unsupervised learning: neighbourhood segments

I applied k-means clustering to the 72 neighbourhoods with at least 50 listings, using median price, share of entire homes, number of listings and review recency. The elbow method suggested **k = 4**:

| Segment | Neighbourhoods | Median price | Examples |
|---|---|---|---|
| **Premium core** | 23 | \$150 | Midtown, Chelsea, Financial District, West Village, Greenpoint |
| **High-volume hubs** | 12 | \$110 | Bedford-Stuyvesant, Williamsburg, Harlem, Bushwick, Hell's Kitchen |
| **Value: slower turnover** | 13 | \$75 | Washington Heights, Prospect-Lefferts Gardens, Sunset Park |
| **Value: high turnover** | 24 | \$68 | East Flatbush, Flushing, Flatbush, Ridgewood |

![Neighbourhood segments](images/09_neighbourhood_segments.png)

---

## 5. Results

| Question | Finding |
|---|---|
| Biggest price drivers | Location (borough and neighbourhood) and room type |
| Manhattan vs Brooklyn | +57% median price (\$149 vs \$95) |
| Private room vs entire home | −48%, after controlling for location |
| Most / least expensive neighbourhood | Tribeca \$305 / Corona \$40 |
| Best model | Ridge regression with title text: MAE \$41.8, R² 0.65 |
| Market segments | 4: Premium core, High-volume hubs, two Value segments |

## 6. Conclusion

Location and room type set the baseline price of a New York Airbnb, and the listing title fine-tunes it. A simple, interpretable Ridge model gives a new host a data-driven starting price with a typical error of about \$42 a night. It performs as well as a more complex random forest. The neighbourhood segments help hosts and investors understand the market they are entering. Features the data doesn't capture (size, amenities, photos and reviews) are the main source of the remaining error.

## 7. Recommendations for future iterations

1. **Richer features:** bedrooms, bathrooms, capacity, amenities, review scores and minimum nights from the full [Inside Airbnb](http://insideairbnb.com/get-the-data/) dataset. These would likely improve the model the most.
2. **Geography:** latitude and longitude for distance to landmarks and subway stations, plus an interactive map.
3. **More time periods:** data from several years to study seasonality, COVID-19 and the impact of NYC's 2023 short-term rental law (Local Law 18).
4. **Stronger models:** tuned gradient boosting (for example XGBoost or LightGBM) and sentence embeddings of titles, weighed against the loss of interpretability.
5. **Price ranges:** quantile regression to give hosts a realistic range rather than a single number.
6. **Deployment:** a small Streamlit app where anyone can get a suggested price for a listing.
7. **Better outlier handling:** automatic detection of suspicious prices instead of a fixed \$1,000 cap.

---

## Repository structure

```
airbnb-nyc-market-trends/
├── index.html                      # Project website / interactive dashboard (GitHub Pages)
├── README.md                       # This write-up
├── requirements.txt                # Python packages needed to run the notebook
├── notebooks/
│   └── airbnb_market_trends.ipynb  # Full analysis: cleaning, EDA, modelling
├── data/
│   ├── raw/                        # Original files (CSV, Excel, TSV)
│   └── processed/                  # Clean dataset, neighbourhood segments, summary for the website
└── images/                         # Charts used in the README and website
```

## How to run

```bash
git clone https://github.com/Rmajar/airbnb-nyc-market-trends.git
cd airbnb-nyc-market-trends
pip install -r requirements.txt
jupyter notebook notebooks/airbnb_market_trends.ipynb
```

*Data: DataCamp / Inside Airbnb, used for educational purposes.*

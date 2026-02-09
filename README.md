# Amazon Fashion Discovery Engine

A machine learning-based recommendation system for women's apparel using text, visual, and categorical features to suggest similar fashion products from Amazon's catalog.

## Project Overview

This project implements a content-based recommendation engine for women's tops/apparel using multiple similarity approaches:
- **Text-based similarity** using various NLP techniques (BoW, TF-IDF, Word2Vec)
- **Visual similarity** using deep learning features extracted via VGG16
- **Categorical similarity** based on brand and color attributes
- **Weighted hybrid approach** combining all features for enhanced recommendations

The system processes 183,000+ fashion products and recommends visually and contextually similar items based on product titles, images, brands, and colors.

---

## 📂 Dataset

### Download Instructions
Download the dataset from Kaggle:
```
https://www.kaggle.com/datasets/ajaysh/women-apparel-recommendation-engine-amazoncom
```

The dataset file `tops_fashion.json` should be placed in the same directory as the notebook.

### Dataset Description
- **Format**: JSON
- **Original Size**: ~183,000 products
- **Final Working Dataset**: ~16,000 products (after deduplication and cleaning)
- **Source**: Amazon Product Advertising API

### Key Features Used
1. **asin** - Amazon Standard Identification Number (unique product ID)
2. **brand** - Brand name of the product
3. **color** - Color information (may contain multiple colors)
4. **product_type_name** - Type of apparel (SHIRT/TSHIRT, etc.)
5. **medium_image_url** - URL of the product image
6. **title** - Product title/description
7. **formatted_price** - Price of the product

---

## Tech Stack & Libraries

### Core Libraries
- **Python 3.7+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization
- **Plotly** - Interactive visualizations

### Natural Language Processing
- **NLTK** - Text preprocessing and tokenization
- **BeautifulSoup** - HTML parsing
- **scikit-learn** - Feature extraction (CountVectorizer, TfidfVectorizer)
- **Gensim** - Word2Vec embeddings

### Deep Learning & Computer Vision
- **TensorFlow/Keras** - Deep learning framework
- **VGG16** - Pre-trained CNN for image feature extraction
- **PIL (Pillow)** - Image processing

### Machine Learning
- **scikit-learn** - Similarity metrics (cosine similarity, pairwise distances)
- **SciPy** - Sparse matrix operations

---

## Installation & Usage

### Prerequisites
```bash
# Clone the repository or download the files
# Ensure you have Python 3.7+ installed
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Download Required Resources
```python
# Download NLTK data (run once)
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

### Download Dataset
1. Download `tops_fashion.json` from the Kaggle link above
2. Place it in the project root directory

### Run the Notebook
```bash
jupyter notebook Amazon-fashion-discovery-engine-fixed.ipynb
```

---

## Methodology

### 1. Data Cleaning & Preprocessing
- **Loaded** 183k products from JSON format
- **Handled missing values**: Replaced null values in brand and color with "-"
- **Text cleaning**: Removed HTML tags, special characters, and stopwords
- **Deduplication**: 
  - Stage 1: Removed products with identical titles (reduced to ~25k)
  - Stage 2: Removed products with high title similarity (final: ~16k products)

### 2. Text Processing

#### Tokenization & Cleaning
- Converted titles to lowercase
- Removed punctuation and special characters
- Tokenized using NLTK
- Removed English stopwords
- Created a clean text corpus

#### Text Vectorization Techniques
1. **Bag of Words (BoW)**: Simple word frequency representation
2. **TF-IDF**: Term frequency-inverse document frequency weighting
3. **Average Word2Vec**: Mean of word embeddings for each title
4. **TF-IDF Weighted Word2Vec**: Word2Vec weighted by TF-IDF scores (best performance)

### 3. Categorical Feature Engineering
- **Brand Encoding**: One-hot encoding using CountVectorizer
- **Color Encoding**: One-hot encoding for color attributes
- Handled multi-value color features (e.g., "red and black stripes")

### 4. Visual Feature Extraction
- Used **VGG16** pre-trained on ImageNet
- Removed top classification layers
- Extracted 4096-dimensional feature vectors from `fc2` layer
- Processed ~16k product images
- **Note**: Performance was suboptimal due to domain mismatch (ImageNet vs. fashion)

### 5. Similarity Computation
- **Cosine Similarity**: Primary metric for text and categorical features
- **Euclidean Distance**: Used for combined feature vectors
- Implemented weighted similarity combining:
  - Text features (weight: customizable)
  - Brand features (weight: customizable)
  - Color features (weight: customizable)
  - Image features (weight: customizable)

### 6. Recommendation System
- Input: Product ASIN or index
- Output: Top-N similar products with:
  - Product images
  - Brand information
  - Color details
  - Similarity scores
  - Visual comparison

---

## Key Findings & Observations

### Best Performing Approach
✅ **TF-IDF Weighted Word2Vec** + Brand + Color (without image features)
- Most relevant recommendations
- Semantically similar products
- Consistent with user expectations

### Image Features Performance
⚠️ Including VGG16 features **degraded** recommendation quality:
- Increased similarity distances
- Less relevant recommendations
- Performance deteriorated with higher weights

**Reason**: VGG16 was trained on ImageNet (general objects), not fashion-specific images

### Recommendations for Improvement
1. **Fine-tune VGG16** on fashion/apparel datasets
2. Use fashion-specific pre-trained models (e.g., DeepFashion)
3. Experiment with newer architectures (ResNet, EfficientNet)
4. Consider multi-modal learning approaches

---

## Model Configurations

### Text-Only Recommendations
- Best for finding semantically similar products
- Fast computation
- High relevance

### Text + Brand + Color
- **Recommended configuration**
- Balances semantic and visual similarity
- Most commercially viable

### Full Hybrid (Text + Brand + Color + Image)
- Experimental
- Requires domain-specific fine-tuning
- Currently not recommended for production

---




import streamlit as st
import pandas as pd
import numpy as np
import re
import html
import unicodedata
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_palette("tab10")
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

st.set_page_config(page_title="NLP EDA - Disaster Tweets", layout="wide", initial_sidebar_state="expanded")

# Regex patterns
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")

# Global NLP resources
STOPWORDS = None
Lemmatizer = None

def ensure_nltk():
    """Download and import NLTK resources with fallback."""
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
    except Exception:
        import nltk
        for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt"]:
            nltk.download(pkg, quiet=True)
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
    return stopwords, WordNetLemmatizer

def init_nlp_resources():
    """Initialize global NLTK resources."""
    global STOPWORDS, Lemmatizer
    if STOPWORDS is None or Lemmatizer is None:
        sw, WNL = ensure_nltk()
        STOPWORDS = set(sw.words("english"))
        Lemmatizer = WNL()

# ========== TEXT PROCESSING FUNCTIONS ==========

def clean_text(text):
    """Clean and tokenize text with lemmatization."""
    if pd.isna(text):
        return []
    text = str(text).lower()
    try:
        text = html.unescape(text)
    except Exception:
        import html as _html
        text = _html.unescape(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = re.findall(r"[a-z]+", text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2 and t not in {"amp","lt","gt","rt","via"}]
    tokens = [Lemmatizer.lemmatize(t, pos="v") for t in tokens]
    return tokens

def raw_tokens(text):
    """Tokenize without stopword removal."""
    text = URL_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", str(text).lower())
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except LookupError:
        return re.findall(r"[a-z]+", text)

def extract_elements(text):
    """Extract URLs, mentions, hashtags, emojis."""
    urls = URL_RE.findall(text)
    mentions = MENTION_RE.findall(text)
    hashtags = HASHTAG_RE.findall(text)
    try:
        import emoji as emoji_lib
        emojis = [e["emoji"] for e in emoji_lib.emoji_list(text)]
    except ImportError:
        emojis = []
    return urls, mentions, hashtags, emojis

def count_non_ascii(text):
    """Count non-ASCII characters."""
    return sum(1 for c in text if ord(c) > 127)

def has_unicode_issue(text):
    """Check for Unicode normalization issues."""
    normalized = unicodedata.normalize("NFKD", text)
    return text != normalized

# ========== PLOTTING FUNCTIONS ==========

def plot_ngrams(grouped_tokens, n=1, top_k=15, title=None):
    """Plot top n-grams for each class."""
    num_classes = len(grouped_tokens)
    fig, axes = plt.subplots(1, num_classes, figsize=(6 * max(1, num_classes), 5), squeeze=False)
    axes = axes.flatten()
    for ax, (label, tokens_list) in zip(axes, grouped_tokens.items()):
        all_ngrams = []
        for tokens in tokens_list:
            if not tokens or len(tokens) < n:
                continue
            all_ngrams.extend(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
        freq = Counter(all_ngrams).most_common(top_k)
        ax.clear()
        if freq:
            grams, counts = zip(*freq)
            gram_strs = [" ".join(g) for g in grams]
            ax.barh(gram_strs[::-1], list(counts)[::-1], color="steelblue")
        else:
            ax.text(0.5, 0.5, "No n-grams", ha="center", va="center", fontsize=12, alpha=0.7)
        ax.set_title(f"Class {label}")
        ax.set_xlabel("Frequency")
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig

# ========== DATA LOADING ==========

@st.cache_data
def load_data(uploaded_file=None):
    """Load dataset from uploaded file or local train.csv."""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        try:
            df = pd.read_csv("train.csv")
        except FileNotFoundError:
            return None
    df.columns = df.columns.str.lower()
    return df

def preprocess_data(df):
    """Run full preprocessing pipeline."""
    init_nlp_resources()
    
    # Basic cleaning
    df_clean = df.drop_duplicates(subset="text").reset_index(drop=True)
    df_clean = df_clean[~(df_clean["text"].isna() | (df_clean["text"].str.strip() == ""))].reset_index(drop=True)
    
    # Retweet flag
    df_clean["is_retweet"] = df_clean["text"].str.startswith("RT @", na=False).astype(int)
    
    # Length features
    df_clean["char_len"] = df_clean["text"].str.len()
    try:
        from nltk.tokenize import TweetTokenizer
        tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True, strip_handles=False)
        df_clean["token_len"] = df_clean["text"].apply(lambda t: len(tokenizer.tokenize(t)))
    except:
        df_clean["token_len"] = df_clean["text"].str.split().str.len()
    
    # Extract elements
    extracted = df_clean["text"].apply(extract_elements)
    df_clean["urls"] = extracted.apply(lambda x: x[0])
    df_clean["mentions"] = extracted.apply(lambda x: x[1])
    df_clean["hashtags"] = extracted.apply(lambda x: x[2])
    df_clean["emojis"] = extracted.apply(lambda x: x[3])
    df_clean["n_urls"] = df_clean["urls"].str.len()
    df_clean["n_mentions"] = df_clean["mentions"].str.len()
    df_clean["n_hashtags"] = df_clean["hashtags"].str.len()
    df_clean["n_emojis"] = df_clean["emojis"].str.len()
    
    # Punctuation and case
    df_clean["n_exclaim"] = df_clean["text"].str.count(r"!")
    df_clean["n_question"] = df_clean["text"].str.count(r"\?")
    df_clean["upper_ratio"] = df_clean["text"].apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )
    
    # Language and encoding features
    df_clean["n_non_ascii"] = df_clean["text"].apply(count_non_ascii)
    df_clean["has_unicode_issue"] = df_clean["text"].apply(has_unicode_issue)
    
    # Tokenization
    df_clean["tokens"] = df_clean["text"].apply(clean_text)
    df_clean["raw_tokens"] = df_clean["text"].apply(raw_tokens)
    df_clean["n_stopwords"] = df_clean["raw_tokens"].apply(lambda toks: sum(1 for t in toks if t in STOPWORDS))
    df_clean["n_content"] = df_clean["raw_tokens"].apply(len) - df_clean["n_stopwords"]
    
    return df_clean

# ========== EDA SECTIONS ==========

def section_dataset_overview(df):
    """1. Dataset Overview"""
    st.header("1. Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        if "target" in df.columns:
            st.metric("Classes", df["target"].nunique())
    
    st.subheader("Data Preview")
    st.dataframe(df.head(10))
    
    st.subheader("Data Types & Missing Values")
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isnull().sum(),
        "missing_%": (df.isnull().sum() / len(df) * 100).round(2)
    })
    st.dataframe(info_df[info_df["missing"] > 0] if info_df["missing"].sum() > 0 else info_df)
    
    st.subheader("Cardinality")
    for col in ["keyword", "location", "target"]:
        if col in df.columns:
            n_unique = df[col].nunique()
            st.write(f"**{col}**: {n_unique} unique values")
            with st.expander(f"Top 10 {col} values"):
                st.write(df[col].value_counts().head(10))

def section_text_quality(df_clean):
    """2. Text Quality and Cleaning"""
    st.header("2. Text Quality & Cleaning")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tweets After Deduplication", f"{len(df_clean):,}")
    with col2:
        st.metric("Retweets", f"{df_clean['is_retweet'].sum():,}")
    with col3:
        st.metric("Retweet %", f"{df_clean['is_retweet'].mean()*100:.1f}%")
    
    st.subheader("Tweet Length Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    if "target" in df_clean.columns:
        for label, grp in df_clean.groupby("target"):
            axes[0].hist(grp["char_len"], bins=40, alpha=0.6, label=f"Class {label}")
            axes[1].hist(grp["token_len"], bins=40, alpha=0.6, label=f"Class {label}")
        axes[0].legend()
        axes[1].legend()
    else:
        axes[0].hist(df_clean["char_len"], bins=40, alpha=0.6)
        axes[1].hist(df_clean["token_len"], bins=40, alpha=0.6)
    
    axes[0].set_xlabel("Character Length")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Character Length Distribution")
    axes[1].set_xlabel("Token Count")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Token Count Distribution")
    fig.tight_layout()
    st.pyplot(fig)
    
    st.subheader("Tweet Length Statistics")
    st.write(df_clean[["char_len", "token_len"]].describe().round(2))
    
    st.subheader("Element Counts (URLs, Mentions, Hashtags, Emojis)")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, ["n_urls", "n_mentions", "n_hashtags", "n_emojis"]):
        df_clean[col].value_counts().sort_index().plot.bar(ax=ax, color="coral")
        ax.set_title(col.replace("n_", "# ").title())
        ax.set_xlabel("Count per tweet")
        ax.set_ylabel("Frequency")
    fig.tight_layout()
    st.pyplot(fig)
    
    st.write(df_clean[["n_urls", "n_mentions", "n_hashtags", "n_emojis"]].describe().round(2))

def section_lexical_analysis(df_clean):
    """3. Lexical and Surface-Level Analysis"""
    st.header("3. Lexical Analysis")
    
    # N-grams
    st.subheader("Top N-grams by Class")
    if "target" in df_clean.columns:
        grouped_tokens = {label: grp["tokens"].tolist() for label, grp in df_clean.groupby("target")}
    else:
        grouped_tokens = {0: df_clean["tokens"].tolist()}
    
    tab1, tab2, tab3 = st.tabs(["Unigrams", "Bigrams", "Trigrams"])
    
    with tab1:
        fig = plot_ngrams(grouped_tokens, n=1, top_k=15, title="Top-15 Unigrams by Class")
        st.pyplot(fig)
    
    with tab2:
        fig = plot_ngrams(grouped_tokens, n=2, top_k=15, title="Top-15 Bigrams by Class")
        st.pyplot(fig)
    
    with tab3:
        fig = plot_ngrams(grouped_tokens, n=3, top_k=15, title="Top-15 Trigrams by Class")
        st.pyplot(fig)
    
    # Hashtag analysis
    st.subheader("Hashtag Analysis")
    all_hashtags = [h.lower() for h_list in df_clean["hashtags"] for h in h_list]
    st.write(f"Total hashtag occurrences: **{len(all_hashtags):,}**")
    st.write(f"Unique hashtags: **{len(set(all_hashtags)):,}**")
    
    top_hashtags = Counter(all_hashtags).most_common(25)
    if top_hashtags:
        ht, ht_counts = zip(*top_hashtags)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(list(ht)[::-1], list(ht_counts)[::-1], color="steelblue")
        ax.set_title("Top-25 Hashtags")
        ax.set_xlabel("Frequency")
        fig.tight_layout()
        st.pyplot(fig)
    
    # Per-class hashtags
    if "target" in df_clean.columns:
        st.subheader("Top Hashtags per Class")
        for label, grp in df_clean.groupby("target"):
            ht_class = [h.lower() for h_list in grp["hashtags"] for h in h_list]
            top = Counter(ht_class).most_common(10)
            with st.expander(f"Class {label} top hashtags"):
                for h, c in top:
                    st.write(f"{h}: {c}")
    
    # Stopwords vs content
    st.subheader("Stopword vs Content Word Comparison")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    if "target" in df_clean.columns:
        df_clean.groupby("target")["n_stopwords"].mean().plot.bar(ax=axes[0], rot=0, color="coral")
        df_clean.groupby("target")["n_content"].mean().plot.bar(ax=axes[1], rot=0, color="steelblue")
        st.write(df_clean.groupby("target")[["n_stopwords", "n_content"]].mean().round(2))
    else:
        pd.Series([df_clean["n_stopwords"].mean()]).plot.bar(ax=axes[0], rot=0, color="coral")
        pd.Series([df_clean["n_content"].mean()]).plot.bar(ax=axes[1], rot=0, color="steelblue")
    
    axes[0].set_title("Avg Stopword Tokens")
    axes[0].set_xlabel("Class")
    axes[1].set_title("Avg Content Tokens")
    axes[1].set_xlabel("Class")
    fig.tight_layout()
    st.pyplot(fig)
    
    # Punctuation and capitalization
    st.subheader("Punctuation & Capitalization Patterns")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [
        ("n_exclaim", "Exclamation marks"),
        ("n_question", "Question marks"),
        ("upper_ratio", "Uppercase ratio"),
    ]
    
    if "target" in df_clean.columns:
        for ax, (col, label) in zip(axes, metrics):
            df_clean.groupby("target")[col].mean().plot.bar(ax=ax, rot=0, color="orange")
            ax.set_title(label)
            ax.set_xlabel("Class")
        st.write(df_clean.groupby("target")[["n_exclaim", "n_question", "upper_ratio"]].mean().round(4))
    else:
        for ax, (col, label) in zip(axes, metrics):
            pd.Series([df_clean[col].mean()]).plot.bar(ax=ax, rot=0, color="orange")
            ax.set_title(label)
    
    fig.suptitle("Urgency/Emotional Intensity Signals", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    
    # Emoji usage
    st.subheader("Emoji Usage by Class")
    if "target" in df_clean.columns:
        for label, grp in df_clean.groupby("target"):
            all_emj = [e for e_list in grp["emojis"] for e in e_list]
            top = Counter(all_emj).most_common(10)
            if top:
                with st.expander(f"Class {label} top emojis"):
                    for emoji, count in top:
                        st.write(f"{emoji}: {count}")

def section_language_encoding(df_clean):
    """4. Language and Encoding"""
    st.header("4. Language and Encoding")
    
    # Language detection
    st.subheader("Language Detection (Sample)")
    try:
        from langdetect import detect, LangDetectException
        
        SAMPLE_SIZE = min(500, len(df_clean))
        sample_df = df_clean.sample(SAMPLE_SIZE, random_state=42).copy()
        
        def safe_detect(text):
            try:
                return detect(text)
            except LangDetectException:
                return "unknown"
        
        sample_df["lang"] = sample_df["text"].apply(safe_detect)
        
        lang_counts = sample_df["lang"].value_counts()
        st.write(f"**Language distribution (n={SAMPLE_SIZE} sample):**")
        st.write(lang_counts.head(10))
        
        fig, ax = plt.subplots(figsize=(10, 4))
        lang_counts.head(10).plot.bar(ax=ax, rot=45, color="teal")
        ax.set_title("Top-10 Detected Languages")
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig)
        
    except ImportError:
        st.warning("langdetect not installed. Run: pip install langdetect")
    
    # Encoding and normalization
    st.subheader("Encoding and Normalization Issues")
    
    has_non_ascii = (df_clean["n_non_ascii"] > 0).sum()
    st.write(f"Tweets with non-ASCII characters: **{has_non_ascii:,}** ({has_non_ascii/len(df_clean)*100:.2f}%)")
    
    st.write("**Sample tweets with non-ASCII chars:**")
    non_ascii_samples = df_clean[df_clean["n_non_ascii"] > 3]["text"].head(5)
    for i, txt in enumerate(non_ascii_samples, 1):
        st.write(f"{i}. {txt[:120]}...")
    
    unicode_issues = df_clean["has_unicode_issue"].sum()
    st.write(f"\nTweets with Unicode normalization differences: **{unicode_issues:,}**")

def section_temporal_geographic(df_clean):
    """5. Temporal and Geographic Analysis"""
    st.header("5. Temporal and Geographic Analysis")
    
    # Temporal distribution
    st.subheader("Temporal Distribution of Tweets")
    
    if "created_at" in df_clean.columns:
        df_clean["created_at"] = pd.to_datetime(df_clean["created_at"], errors="coerce")
        df_clean["hour"] = df_clean["created_at"].dt.hour
        df_clean["day"] = df_clean["created_at"].dt.date
        df_clean["dow"] = df_clean["created_at"].dt.day_name()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        df_clean.groupby("hour").size().plot(ax=axes[0], marker="o", color="purple")
        axes[0].set_title("Tweets per Hour")
        axes[0].set_xlabel("Hour of Day")
        axes[0].set_ylabel("Count")
        
        if "target" in df_clean.columns:
            df_clean.groupby(["day", "target"]).size().unstack(fill_value=0).plot(ax=axes[1])
        else:
            df_clean.groupby("day").size().plot(ax=axes[1])
        axes[1].set_title("Daily Tweet Volume")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Count")
        
        fig.tight_layout()
        st.pyplot(fig)
    else:
        st.info("No 'created_at' column found in dataset. Temporal analysis requires a timestamp.")
    
    # Geographic information
    st.subheader("Geographic Information Analysis")
    
    if "location" in df_clean.columns:
        loc_filled = df_clean["location"].dropna()
        st.write(f"Tweets with location field: **{len(loc_filled):,}** ({len(loc_filled)/len(df_clean)*100:.1f}%)")
        
        top_locations = loc_filled.value_counts().head(20)
        st.write("**Top-20 declared locations:**")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        top_locations.plot.barh(ax=ax, color="green")
        ax.invert_yaxis()
        ax.set_title("Top-20 User-Declared Locations")
        ax.set_xlabel("Count")
        fig.tight_layout()
        st.pyplot(fig)
        
        if "target" in df_clean.columns:
            st.write("\n**Location presence by class:**")
            st.write(df_clean.groupby("target")["location"].apply(lambda s: s.notna().sum()))
    else:
        st.info("No 'location' column found in dataset.")

def section_class_analysis(df_clean):
    """6. Label and Class Analysis"""
    st.header("6. Class Distribution & Analysis")
    
    if "target" not in df_clean.columns:
        st.warning("No 'target' column found in dataset.")
        return
    
    label_counts = df_clean["target"].value_counts().sort_index()
    label_pct = df_clean["target"].value_counts(normalize=True).sort_index() * 100
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Class 0 (Not Disaster)", f"{label_counts.get(0, 0):,}")
    with col2:
        st.metric("Class 1 (Disaster)", f"{label_counts.get(1, 0):,}")
    with col3:
        imbalance = label_counts.max() / label_counts.min() if len(label_counts) > 1 else 1
        st.metric("Imbalance Ratio", f"{imbalance:.2f}")
    
    st.subheader("Class Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    label_counts.plot.bar(ax=axes[0], rot=0, color=["#4C72B0", "#DD8452"])
    axes[0].set_title("Absolute Count by Class")
    axes[0].set_xlabel("Target")
    axes[0].set_ylabel("Count")
    for bar, val in zip(axes[0].patches, label_counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                     str(val), ha="center")
    
    axes[1].pie(label_counts.values, labels=[f"Class {l}" for l in label_counts.index],
                autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"], startangle=90)
    axes[1].set_title("Class Proportion")
    
    fig.tight_layout()
    st.pyplot(fig)
    
    st.subheader("Feature Statistics by Class")
    feature_cols = ["char_len", "token_len", "n_hashtags", "n_urls",
                    "n_mentions", "n_emojis", "n_exclaim", "upper_ratio"]
    available_cols = [c for c in feature_cols if c in df_clean.columns]
    
    if available_cols:
        class_stats = df_clean.groupby("target")[available_cols].mean().T
        class_stats.columns = [f"Class {i}" for i in class_stats.columns]
        st.dataframe(class_stats.round(4))
        
        # Correlation heatmap
        st.subheader("Feature Correlation with Target")
        corr_cols = available_cols + ["target"]
        corr_df = df_clean[corr_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, linewidths=0.5)
        ax.set_title("Feature Correlation Matrix")
        fig.tight_layout()
        st.pyplot(fig)
    
    # Label noise inspection
    st.subheader("Label Noise Inspection - Random Samples per Class")
    for label in df_clean["target"].unique():
        with st.expander(f"Class {label} random samples"):
            sample = df_clean[df_clean["target"] == label]["text"].sample(5, random_state=42)
            for i, txt in enumerate(sample, 1):
                st.write(f"[{i}] {txt[:160]}")

def section_sentiment_analysis(df_clean):
    """7. Sentiment and Emotion"""
    st.header("7. Sentiment & Emotion Analysis")
    
    # VADER sentiment
    st.subheader("VADER Sentiment Analysis")
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        
        with st.spinner("Computing VADER scores..."):
            sia = SentimentIntensityAnalyzer()
            vader_scores = df_clean["text"].apply(lambda t: pd.Series(sia.polarity_scores(t)))
            df_clean[["vader_neg", "vader_neu", "vader_pos", "vader_compound"]] = vader_scores
        
        if "target" in df_clean.columns:
            st.write(df_clean.groupby("target")[["vader_neg", "vader_neu", "vader_pos", "vader_compound"]].mean().round(4))
            
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            for ax, col in zip(axes, ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]):
                for label, grp in df_clean.groupby("target"):
                    ax.hist(grp[col], bins=30, alpha=0.6, label=f"Class {label}")
                ax.set_title(col.replace("vader_", "VADER ").title())
                ax.legend()
            fig.suptitle("VADER Sentiment Distributions", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
        else:
            st.write(vader_scores.describe().round(4))
    
    except ImportError:
        st.warning("vaderSentiment not installed. Run: pip install vaderSentiment")
    
    # Emotion lexicon
    st.subheader("Emotion Detection (Keyword Lexicon)")
    EMOTION_LEXICON = {
        "fear": ["afraid", "scared", "fear", "terrified", "panic", "horror", "dread", "frightened"],
        "sadness": ["sad", "tragic", "grief", "mourn", "devastated", "crying", "death", "killed", "victims"],
        "anger": ["angry", "furious", "outrage", "rage", "hate", "disgusted", "blame"],
        "urgency": ["help", "emergency", "urgent", "sos", "evacuate", "rescue", "trapped", "now", "asap"],
    }
    
    def detect_emotions(text):
        text_l = text.lower()
        return {emotion: int(any(kw in text_l for kw in kws))
                for emotion, kws in EMOTION_LEXICON.items()}
    
    emotion_df = df_clean["text"].apply(detect_emotions).apply(pd.Series)
    for col in emotion_df.columns:
        if col not in df_clean.columns:
            df_clean[col] = emotion_df[col]
    
    if "target" in df_clean.columns:
        st.write("**Emotion Presence by Class (Proportion):**")
        st.write(df_clean.groupby("target")[list(EMOTION_LEXICON.keys())].mean().round(4))
        
        fig, axes = plt.subplots(1, len(EMOTION_LEXICON), figsize=(15, 4))
        for ax, emotion in zip(axes, EMOTION_LEXICON):
            df_clean.groupby("target")[emotion].mean().plot.bar(ax=ax, rot=0, color="purple")
            ax.set_title(emotion.capitalize())
            ax.set_ylim(0, 1)
            ax.set_ylabel("Proportion")
            ax.set_xlabel("Class")
        fig.suptitle("Emotion Presence by Class", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)

def section_entities_topics(df_clean):
    """8. Entities, Topics, and Semantics"""
    st.header("8. Entities, Topics, and Semantics")
    
    # NER with spaCy
    st.subheader("Named Entity Recognition (NER)")
    try:
        import spacy
        nlp_spacy = spacy.load("en_core_web_sm")
        
        SAMPLE_NER = min(300, len(df_clean))
        sample_texts = df_clean["text"].sample(SAMPLE_NER, random_state=42).tolist()
        
        entity_counter = Counter()
        type_counter = Counter()
        
        with st.spinner(f"Processing {SAMPLE_NER} tweets with spaCy..."):
            for doc in nlp_spacy.pipe(sample_texts, batch_size=64, disable=["tagger", "parser"]):
                for ent in doc.ents:
                    entity_counter[ent.text.lower()] += 1
                    type_counter[ent.label_] += 1
        
        st.write("**Top entity types found:**")
        st.write(dict(type_counter.most_common(10)))
        
        st.write("\n**Top named entities:**")
        st.write(dict(entity_counter.most_common(15)))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        types, t_counts = zip(*type_counter.most_common(10)) if type_counter else ([], [])
        if types:
            axes[0].barh(list(types)[::-1], list(t_counts)[::-1], color="skyblue")
            axes[0].set_title("Top NER Label Types")
        
        ents, e_counts = zip(*entity_counter.most_common(15)) if entity_counter else ([], [])
        if ents:
            axes[1].barh(list(ents)[::-1], list(e_counts)[::-1], color="lightcoral")
            axes[1].set_title("Top Named Entities")
        
        fig.suptitle(f"NER Analysis (n={SAMPLE_NER} tweets)", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        
    except (ImportError, OSError) as e:
        st.warning(f"spaCy not available: {e}")
        st.info("Run: pip install spacy && python -m spacy download en_core_web_sm")
    
    # Topic modeling with LDA
    st.subheader("Topic Modeling (LDA)")
    
    if st.button("Run LDA Topic Modeling"):
        from sklearn.decomposition import LatentDirichletAllocation
        from sklearn.feature_extraction.text import CountVectorizer
        
        with st.spinner("Training LDA model..."):
            corpus = df_clean["tokens"].apply(lambda toks: " ".join(toks))
            
            lda_vectorizer = CountVectorizer(max_features=3000, min_df=5, max_df=0.90)
            dtm = lda_vectorizer.fit_transform(corpus)
            
            N_TOPICS = 6
            lda_model = LatentDirichletAllocation(
                n_components=N_TOPICS,
                max_iter=15,
                learning_method="online",
                random_state=42,
                n_jobs=-1,
            )
            lda_model.fit(dtm)
            
            vocab = lda_vectorizer.get_feature_names_out()
            N_TOP_WORDS = 10
            
            st.write(f"**Top-{N_TOP_WORDS} words per LDA topic:**\n")
            for i, topic in enumerate(lda_model.components_):
                top_idx = topic.argsort()[-N_TOP_WORDS:][::-1]
                top_words = [vocab[j] for j in top_idx]
                st.write(f"**Topic {i+1}**: {' | '.join(top_words)}")
            
            doc_topics = lda_model.transform(dtm)
            df_clean["lda_topic"] = doc_topics.argmax(axis=1)
            st.write("\n**Tweets per LDA topic:**")
            st.write(df_clean["lda_topic"].value_counts().sort_index())
    
    # Embedding-based clustering
    st.subheader("Embedding-based Clustering (SBERT + UMAP)")
    
    if st.button("Generate Embeddings & Cluster"):
        EMBEDDING_SAMPLE = min(500, len(df_clean))
        emb_sample = df_clean.sample(EMBEDDING_SAMPLE, random_state=42).reset_index(drop=True)
        
        try:
            from sentence_transformers import SentenceTransformer
            
            with st.spinner("Encoding tweets with SBERT..."):
                sbert = SentenceTransformer("all-MiniLM-L6-v2")
                embeddings = sbert.encode(emb_sample["text"].tolist(), batch_size=64,
                                          show_progress_bar=False, convert_to_numpy=True)
            
            st.write(f"Embedding matrix: {embeddings.shape}")
            
            try:
                import umap
                reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
                emb_2d = reducer.fit_transform(embeddings)
                method = "UMAP"
            except ImportError:
                from sklearn.manifold import TSNE
                emb_2d = TSNE(n_components=2, random_state=42, perplexity=30,
                              n_iter=500).fit_transform(embeddings)
                method = "t-SNE"
            
            fig, ax = plt.subplots(figsize=(10, 7))
            if "target" in emb_sample.columns:
                for label, color in zip([0, 1], ["#4C72B0", "#DD8452"]):
                    mask = emb_sample["target"] == label
                    ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                               c=color, alpha=0.6, s=15, label=f"Class {label}")
                ax.legend(title="Target", markerscale=2)
            else:
                ax.scatter(emb_2d[:, 0], emb_2d[:, 1], alpha=0.6, s=15)
            
            ax.set_title(f"{method} of SBERT Embeddings (n={EMBEDDING_SAMPLE})", fontweight="bold")
            ax.set_xlabel(f"{method}-1")
            ax.set_ylabel(f"{method}-2")
            fig.tight_layout()
            st.pyplot(fig)
            
        except ImportError:
            st.warning("sentence-transformers not installed. Run: pip install sentence-transformers")

def section_feature_engineering(df_clean):
    """9. Feature Engineering and Model Readiness"""
    st.header("9. Feature Engineering & Model Readiness")
    
    # TF-IDF inspection
    st.subheader("TF-IDF Discriminative Features (Chi-Squared)")
    
    if "target" not in df_clean.columns:
        st.warning("No target column found. Skipping feature selection.")
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.feature_selection import chi2
        
        tfidf = TfidfVectorizer(max_features=5000, min_df=3, max_df=0.90,
                                sublinear_tf=True, ngram_range=(1, 2))
        X_tfidf = tfidf.fit_transform(df_clean["text"])
        y = df_clean["target"].values
        vocab = tfidf.get_feature_names_out()
        
        chi2_scores, _ = chi2(X_tfidf, y)
        top_k = 20
        
        top_pos_idx = chi2_scores.argsort()[-top_k:][::-1]
        st.write("**Top discriminative TF-IDF features (chi-squared):**")
        
        feature_df = pd.DataFrame({
            "feature": [vocab[i] for i in top_pos_idx],
            "chi2_score": [chi2_scores[i] for i in top_pos_idx]
        })
        st.dataframe(feature_df)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([vocab[i] for i in top_pos_idx[::-1]],
                [chi2_scores[i] for i in top_pos_idx[::-1]], color="steelblue")
        ax.set_title(f"Top-{top_k} TF-IDF Features by Chi-Squared Score")
        ax.set_xlabel("Chi-Squared Score")
        fig.tight_layout()
        st.pyplot(fig)
    
    # Engineered feature relevance
    st.subheader("Engineered Feature Relevance (Mutual Information)")
    
    if "target" in df_clean.columns:
        from sklearn.feature_selection import mutual_info_classif
        
        eng_features = [
            "char_len", "token_len", "n_hashtags", "n_urls",
            "n_mentions", "n_emojis", "n_exclaim", "n_question",
            "upper_ratio", "is_retweet", "n_stopwords", "n_content",
        ]
        
        # Add emotion columns if available
        emotion_cols = ["fear", "sadness", "anger", "urgency"]
        eng_features += [c for c in emotion_cols if c in df_clean.columns]
        
        available_features = [f for f in eng_features if f in df_clean.columns]
        
        X_eng = df_clean[available_features].fillna(0).values
        y = df_clean["target"].values
        
        mi_scores = mutual_info_classif(X_eng, y, random_state=42)
        mi_series = pd.Series(mi_scores, index=available_features).sort_values(ascending=False)
        
        st.write("**Mutual Information scores with target:**")
        st.dataframe(mi_series.round(4))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        mi_series.sort_values().plot.barh(ax=ax, color="coral")
        ax.set_title("Feature Mutual Information with Target Label")
        ax.set_xlabel("Mutual Information Score")
        fig.tight_layout()
        st.pyplot(fig)

def section_baseline_model(df_clean):
    """9b. Baseline Model Construction"""
    st.header("9. Baseline Model (TF-IDF + Logistic Regression)")
    
    if "target" not in df_clean.columns:
        st.warning("No 'target' column found. Cannot train model.")
        return
    
    st.info("Click **Train Baseline Model** to run 5-fold cross-validation.")
    
    if st.button("Train Baseline Model"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
        from sklearn.metrics import classification_report, ConfusionMatrixDisplay
        
        with st.spinner("Training models..."):
            texts = df_clean["text"]
            y = df_clean["target"].values
            
            baselines = {
                "Logistic Regression (TF-IDF)": Pipeline([
                    ("tfidf", TfidfVectorizer(max_features=10000, sublinear_tf=True,
                                              ngram_range=(1, 2), min_df=3)),
                    ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
                ]),
                "LinearSVC (TF-IDF)": Pipeline([
                    ("tfidf", TfidfVectorizer(max_features=10000, sublinear_tf=True,
                                              ngram_range=(1, 2), min_df=3)),
                    ("clf", LinearSVC(C=0.5, max_iter=2000, random_state=42)),
                ]),
            }
            
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            results = {}
            
            for name, pipe in baselines.items():
                scores = cross_val_score(pipe, texts, y, cv=cv, scoring="f1", n_jobs=-1)
                results[name] = {"F1 mean": scores.mean(), "F1 std": scores.std()}
                st.write(f"**{name}**: F1 = {scores.mean():.4f} ± {scores.std():.4f}")
            
            st.write("\n**Cross-Validation Results:**")
            st.dataframe(pd.DataFrame(results).T.round(4))
            
            # Train on split
            X_train, X_test, y_train, y_test = train_test_split(
                texts, y, test_size=0.2, stratify=y, random_state=42
            )
            
            best_pipe = baselines["Logistic Regression (TF-IDF)"]
            best_pipe.fit(X_train, y_train)
            y_pred = best_pipe.predict(X_test)
            
            st.subheader("Classification Report (Held-Out Test Set)")
            report = classification_report(y_test, y_pred, target_names=["Not Disaster", "Disaster"], output_dict=True)
            st.dataframe(pd.DataFrame(report).T.round(2))
            
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, display_labels=["Not Disaster", "Disaster"],
                colorbar=False, ax=ax, cmap="Blues"
            )
            ax.set_title("Confusion Matrix - Baseline LR")
            fig.tight_layout()
            st.pyplot(fig)

def section_manual_review(df_clean):
    """10. Annotation Quality and Human Review"""
    st.header("10. Manual Sampling & Error Analysis")
    
    if "target" not in df_clean.columns:
        st.warning("No 'target' column found.")
        return
    
    st.subheader("Stratified Random Samples")
    n_sample = st.slider("Number of samples per class:", 5, 20, 10)
    
    for label in sorted(df_clean["target"].unique()):
        with st.expander(f"Class {label} - {'DISASTER' if label == 1 else 'NOT DISASTER'}"):
            sample = df_clean[df_clean["target"] == label][["text"]].sample(
                min(n_sample, len(df_clean[df_clean["target"] == label])), random_state=42
            )
            for i, (_, row) in enumerate(sample.iterrows(), 1):
                st.write(f"**[{i:02d}]** {row['text']}")
    
    # Inter-annotator agreement (if available)
    st.subheader("Inter-Annotator Agreement")
    if "ann1" in df_clean.columns and "ann2" in df_clean.columns:
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(df_clean["ann1"], df_clean["ann2"])
        st.write(f"**Cohen's Kappa**: {kappa:.4f}")
        interpretation = (
            "Almost perfect (>0.80)" if kappa > 0.80 else
            "Substantial (0.60-0.80)" if kappa > 0.60 else
            "Moderate (0.40-0.60)" if kappa > 0.40 else
            "Fair (0.20-0.40)" if kappa > 0.20 else
            "Slight or less (<0.20)"
        )
        st.write(f"Interpretation: {interpretation}")
    else:
        st.info("No second annotator column found. To compute kappa, need 'ann1' and 'ann2' columns.")

# ========== MAIN APP ==========

def main():
    st.title("NLP EDA Dashboard - Disaster Tweets")
    st.sidebar.title("Navigation")
    
    # File uploader
    uploaded = st.sidebar.file_uploader("Upload train.csv", type=["csv"])
    
    # Load data
    df = load_data(uploaded)
    
    if df is None:
        st.error("No file uploaded and train.csv not found in working directory.")
        st.info("Please upload a CSV file using the sidebar.")
        return
    
    st.sidebar.success(f"Dataset loaded: {len(df):,} rows")
    
    # Preprocessing toggle
    if "df_clean" not in st.session_state:
        st.session_state.df_clean = None
    
    if st.sidebar.button("Run Data Preprocessing", type="primary"):
        with st.spinner("Processing... This may take a moment."):
            st.session_state.df_clean = preprocess_data(df)
        st.sidebar.success("Preprocessing complete!")
    
    # Section selector
    st.sidebar.markdown("---")
    st.sidebar.subheader("EDA Sections")
    
    sections = {
        "Home": None,
        "1. Dataset Overview": section_dataset_overview,
        "2. Text Quality": section_text_quality,
        "3. Lexical Analysis": section_lexical_analysis,
        "4. Language & Encoding": section_language_encoding,
        "5. Temporal & Geographic": section_temporal_geographic,
        "6. Class Distribution": section_class_analysis,
        "7. Sentiment & Emotion": section_sentiment_analysis,
        "8. Entities & Topics": section_entities_topics,
        "9. Feature Engineering": section_feature_engineering,
        "9b. Baseline Model": section_baseline_model,
        "10. Manual Review": section_manual_review,
    }
    
    selection = st.sidebar.radio("Choose section:", list(sections.keys()))
    
    # Render selected section
    if selection == "Home":
        st.markdown("""
        ## Disaster Tweets - EDA Dashboard
        
        Dashboard interactivo para análisis exploratorio de datos del dataset 
        **Real or Not? NLP with Disaster Tweets**.
        """)
        
        st.info("""
        ### IMPORTANTE: Instrucciones de Uso
        
        **Antes de explorar cualquier sección, debes seguir estos pasos:**
        
        1. Asegúrate de que tu archivo `train.csv` esté cargado (usa el botón en la barra lateral o coloca el archivo en este directorio)
        
        2. **PRESIONA EL BOTÓN "Run Data Preprocessing"** en la barra lateral
           - Este paso es OBLIGATORIO antes de usar las demás secciones
           - El procesamiento limpia el texto, extrae características y tokeniza los tweets
           - Solo necesitas hacerlo una vez por sesión
        
        3. Después del procesamiento, selecciona cualquier sección del menú lateral para explorar los datos
        """)
        
        st.warning("Recuerda: La mayoría de las secciones NO funcionarán si no ejecutas el preprocesamiento primero.")
        
        st.markdown("""
        ### Secciones Disponibles
        
        - **1. Dataset Overview**: Resumen general de los datos
        - **2-10**: Análisis detallados (requieren preprocesamiento)
        """)
        
        st.markdown("---")
        
        # Show raw preview
        st.subheader("Vista Previa de Datos")
        st.dataframe(df.head(10))
        
    else:
        func = sections[selection]
        if func:
            # Check if preprocessing is needed
            needs_preprocessing = func.__name__ != "section_dataset_overview"
            
            if needs_preprocessing and st.session_state.df_clean is None:
                st.warning("Please run **Data Preprocessing** first (button in sidebar).")
                st.info("Preprocessing will clean text, extract features, and tokenize tweets.")
            else:
                data_to_use = st.session_state.df_clean if st.session_state.df_clean is not None else df
                func(data_to_use)

if __name__ == "__main__":
    main()

import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. Veritabanı ve Model Kurulumu (Cache ile Hızlandırma) ---

# Bu fonksiyon, veritabanı bağlantısını sadece bir kez açar ve hafızada tutar.
@st.cache_resource
def get_db_connection():
    # Streamlit sunucusunda, dosya ana dizinde olacağı için yol "books.db"
    DB_PATH = "books.db" 
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    
    # Python'daki strip_accents fonksiyonumuzu SQL'e tanıtıyoruz
    conn.create_function("strip_accents", 1, strip_accents)
    return conn

# Bu fonksiyon, TF-IDF modelini sadece bir kez eğitir ve hafızada tutar.
@st.cache_data
def get_vectorizer():
    vectorizer = TfidfVectorizer(
        stop_words="english", 
        max_features=50000,
        strip_accents='unicode'  # 'Fénix'i 'fenix' olarak ele al
    )
    # Not: fit_transform'u burada yapmıyoruz, 
    # çünkü bu sorguya özel aday listesine göre değişir.
    # Sadece 'hazır' vectorizer'ı döndürüyoruz.
    return vectorizer

# --- 2. Yardımcı Fonksiyonlar (Kodunuzdan alındı) ---

def strip_accents(s):
    """Veritabanı metinleri için aksanları kaldırır (é -> e)"""
    if not isinstance(s, str):
        return ""
    return ''.join(c for c in unicodedata.normalize('NFD', s)
                   if unicodedata.category(c) != 'Mn')

# ---- SQL ile aday kitapları çek (Aksanlara duyarsız) ----
def get_candidates(query, conn):
    keywords = query.lower().split()
    
    if not keywords:
        return pd.DataFrame(columns=['id', 'title', 'authors', 'publisher', 'average_rating'])

    fields = ['title', 'authors', 'publisher']
    where_clauses = []
    params = []
    
    for key in keywords:
        processed_key = strip_accents(key) 
        like_key = f"%{processed_key}%"
        for field in fields:
            where_clauses.append(f"strip_accents(lower({field})) LIKE ?")
            params.append(like_key)

    where_sql = " OR ".join(where_clauses)
    
    sql = f"""
    SELECT
        rowid AS id,
        COALESCE(title,'') AS title,
        COALESCE(authors,'') AS authors,
        COALESCE(publisher,'') AS publisher,
        COALESCE(average_rating,0) AS average_rating
    FROM books
    WHERE {where_sql}
    LIMIT 200;
    """
    return pd.read_sql(sql, conn, params=params)

# ---- Arama fonksiyonu (Streamlit için "return" eklendi) ----
def search_books(query, conn, vectorizer, top_k=20, alpha=0.5):
    df = get_candidates(query, conn)

    if len(df) == 0:
        return None # Sonuç bulunamadıysa None döndür

    df["text"] = (
        df["title"].str.lower() + " " +
        df["authors"].str.lower() + " " +
        df["publisher"].str.lower()
    )

    X = vectorizer.fit_transform(df["text"])
    q_vec = vectorizer.transform([query.lower()])

    cosine_scores = cosine_similarity(q_vec, X).ravel()

    r = df["average_rating"].astype(float).values
    r_range = r.max() - r.min()
    if r_range == 0:
        r_norm = np.zeros_like(r)
    else:
        r_norm = (r - r.min()) / (r_range + 1e-9)

    final_score = (1 - alpha) * cosine_scores + alpha * r_norm
    idx = np.argsort(-final_score)[:top_k]
    
    # Sadece yüksek skorlu ve anlamlı sonuçları al
    results = df.iloc[idx]
    final_scores_top = final_score[idx]
    
    # Eğer en iyi sonucun skoru bile çok düşükse (örn: 0.05'ten küçük)
    if final_scores_top.max() < 0.05:
         return None # Anlamlı sonuç yoksa None döndür

    # "print" yerine "return"
    return results

# --- 3. Streamlit Arayüzü (UI) ---

st.title("📚 Kitap Arama Motoru")
st.write("TF-IDF ve Kosinüs Benzerliği kullanan hibrit arama motoru.")

# Hafızadan (cache) bağlantıyı ve vectorizer'ı al
conn = get_db_connection()
vectorizer = get_vectorizer()

# Kullanıcıdan metin girdisi al
q = st.text_input("Kitap, yazar veya yayıncı adı girin:", placeholder="Örn: harry azkaban")

# Eğer kullanıcı bir şey yazıp Enter'a bastıysa (q boş değilse)
if q:
    # Arama fonksiyonunu çalıştır
    results_df = search_books(q, conn, vectorizer)
    
    # Dönen sonucu kontrol et
    if results_df is not None and not results_df.empty:
        st.subheader(f"🔎 '{q}' için bulunan sonuçlar:")
        # Sadece istediğimiz sütunları göster
        st.dataframe(results_df[['title', 'authors', 'average_rating', 'publisher']])
    else:
        # Sonuç yoksa uyarı göster
        st.warning(f"❗ '{q}' ile ilgili anlamlı bir sonuç bulunamadı.")
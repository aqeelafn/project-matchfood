import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

st.set_page_config(page_title="MatchMaker: Terserah Resolver", page_icon="🍔", layout="centered")

# --- LOAD DATA & SESSION STATE UNTUK DATA DINAMIS ---
@st.cache_data
def load_initial_data():
    return pd.read_csv("menu_dataset.csv")

# Memasukkan data ke session_state agar user bisa nambahin data baru tanpa hilang saat direfresh
if 'user_db' not in st.session_state:
    st.session_state.user_db = load_initial_data()

if 'step' not in st.session_state:
    st.session_state.step = 'input_mood'
if 'p1_likes' not in st.session_state:
    st.session_state.p1_likes = []
if 'p2_likes' not in st.session_state:
    st.session_state.p2_likes = []
if 'current_index' not in st.session_state:
    st.session_state.current_index = 0
if 'filtered_df' not in st.session_state:
    st.session_state.filtered_df = pd.DataFrame()

# --- SIDEBAR: FITUR TAMBAH MENU SENDIRI (DYNAMIC INPUT) ---
with st.sidebar:
    st.header("➕ Tambah Menu Favoritmu!")
    st.write("Biar rekomendasinya makin personal.")
    
    with st.form("form_tambah_menu"):
        new_nama = st.text_input("Nama Makanan (Misal: Chicken Teriyaki)")
        new_resto = st.text_input("Nama Restoran (Misal: Hokben)")
        new_kategori = st.selectbox("Kategori", ["Indonesian", "Japanese", "Western", "Fast Food", "Beverage", "Dessert", "Lainnya"])
        new_waktu = st.selectbox("Cocok buat makan?", ["Pagi", "Siang/Malam", "Malam", "Pagi/Siang"])
        new_harga = st.slider("Level Harga (1=Murah, 3=Mahal)", 1, 3, 2)
        new_tags = st.text_input("Kata Kunci/Tags (Misal: manis, ayam, nasi, jepang)")
        
        submit_btn = st.form_submit_button("Simpan ke Database")
        
        if submit_btn and new_nama and new_resto and new_tags:
            new_id = st.session_state.user_db['ID'].max() + 1
            new_row = pd.DataFrame({
                'ID': [new_id], 'Nama_Menu': [new_nama], 'Restoran': [new_resto], 
                'Kategori': [new_kategori], 'Waktu_Makan': [new_waktu], 
                'Tags': [new_tags.lower()], 'Harga_Level': [new_harga], 'Rating': [5.0] # Rating default 5 untuk favorit
            })
            # Menggabungkan data baru ke dataframe yang ada
            st.session_state.user_db = pd.concat([st.session_state.user_db, new_row], ignore_index=True)
            st.success(f"{new_nama} dari {new_resto} berhasil ditambahkan!")

# --- FUNGSI MACHINE LEARNING ---
def get_recommendations(mood_input, df_filtered, top_n=5):
    if df_filtered.empty:
        return df_filtered
        
    tags_list = df_filtered['Tags'].tolist()
    tags_list.insert(0, mood_input.lower()) 
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(tags_list)
    
    sim_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    df_result = df_filtered.copy()
    df_result['Similarity_Score'] = sim_scores
    
    top_items = df_result[df_result['Similarity_Score'] > 0].sort_values(by='Similarity_Score', ascending=False)
    
    if top_items.empty:
        return df_filtered.sample(min(len(df_filtered), top_n))
    return top_items.head(top_n)

# --- HEADER APLIKASI ---
st.title("🍔 MatchMaker Pro")
st.write(f"*Database saat ini: {len(st.session_state.user_db)} menu makanan*")

# --- STEP 1: INPUT MOOD & WAKTU MAKAN ---
if st.session_state.step == 'input_mood':
    st.subheader("Langkah 1: Tentukan Target!")
    
    waktu_makan_pilihan = st.radio("Ini buat makan apa?", ["Pagi (Sarapan)", "Siang/Malam", "Bebas/Kapan Aja"], horizontal=True)
    mood = st.text_input("Lagi pengen makanan yang kaya gimana? (Misal: pedas, kuah, daging)")
    
    if st.button("Filter & Mulai Swipe!", use_container_width=True, type="primary"):
        if mood:
            with st.spinner("AI sedang meracik rekomendasi..."):
                time.sleep(1)
                
                # Pre-filtering berdasarkan waktu makan
                df_temp = st.session_state.user_db.copy()
                if waktu_makan_pilihan == "Pagi (Sarapan)":
                    df_temp = df_temp[df_temp['Waktu_Makan'].str.contains('Pagi')]
                elif waktu_makan_pilihan == "Siang/Malam":
                    df_temp = df_temp[df_temp['Waktu_Makan'].str.contains('Siang|Malam')]
                
                # Jika hasil filter waktu kosong, gunakan semua data
                if df_temp.empty:
                    df_temp = st.session_state.user_db.copy()
                
                st.session_state.filtered_df = get_recommendations(mood, df_temp, top_n=6)
                st.session_state.step = 'p1_swipe'
                st.rerun()
        else:
            st.warning("Mohon isi mood terlebih dahulu!")

# --- FUNGSI RENDER SWIPE CARD ---
def render_swipe_card(player_name, likes_list, next_step):
    df_current = st.session_state.filtered_df
    total_items = len(df_current)
    
    if total_items == 0:
        st.error("Tidak ada menu yang sesuai kriteria. Ulangi pencarian.")
        if st.button("Kembali"):
            st.session_state.step = 'input_mood'
            st.rerun()
        return

    st.progress((st.session_state.current_index) / total_items, text=f"Progress {player_name} ({st.session_state.current_index}/{total_items})")
    
    if st.session_state.current_index < total_items:
        item = df_current.iloc[st.session_state.current_index]
        
        st.markdown(f"### Giliran: **{player_name}**")
        st.info("⚠️ Pemain lain harap buang muka dulu!")
        
        with st.container(border=True):
            st.markdown(f"<h2 style='text-align: center;'>🍽️ {item['Nama_Menu']}</h2>", unsafe_allow_html=True)
            st.markdown(f"<h4 style='text-align: center; color: gray;'>📍 {item['Restoran']}</h4>", unsafe_allow_html=True)
            st.write("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("Waktu", f"{item['Waktu_Makan']}")
            col2.metric("Rating", f"⭐ {item['Rating']}")
            col3.metric("Harga", f"{'💲' * int(item['Harga_Level'])}")
            
            st.write("")
            btn_no, btn_yes = st.columns(2)
            with btn_no:
                if st.button("❌ NGGAK MAU", key=f"no_{player_name}_{item['ID']}", use_container_width=True):
                    st.session_state.current_index += 1
                    st.rerun()
            with btn_yes:
                if st.button("❤️ MAU", key=f"yes_{player_name}_{item['ID']}", use_container_width=True, type="primary"):
                    likes_list.append(item['ID'])
                    st.session_state.current_index += 1
                    st.rerun()
    else:
        st.success(f"✅ {player_name} selesai memilih!")
        if st.button(f"Lanjut ke Tahap Berikutnya", use_container_width=True):
            st.session_state.step = next_step
            st.session_state.current_index = 0
            st.rerun()

# --- STEP 2 & 3: SWIPING ---
if st.session_state.step == 'p1_swipe':
    render_swipe_card("Pemain 1", st.session_state.p1_likes, 'p2_swipe')

if st.session_state.step == 'p2_swipe':
    render_swipe_card("Pemain 2", st.session_state.p2_likes, 'result')

# --- STEP 4: RESULT & GOOGLE MAPS INTEGRATION ---
if st.session_state.step == 'result':
    st.header("🎉 Hasil Matching!")
    match_ids = list(set(st.session_state.p1_likes) & set(st.session_state.p2_likes))
    
    if match_ids:
        st.balloons()
        st.success("YEAY! Kalian sepakat makan ini:")
        matched_items = st.session_state.user_db[st.session_state.user_db['ID'].isin(match_ids)]
        
        for index, row in matched_items.iterrows():
            with st.container(border=True):
                st.markdown(f"### 🏆 {row['Nama_Menu']}")
                st.write(f"🏢 **Restoran:** {row['Restoran']} | 💸 Harga Level: {'💲' * int(row['Harga_Level'])}")
                
                # MAGIC GOOGLE MAPS LINK: Format URL otomatis untuk mencari nama restoran terdekat
                search_query = f"{row['Restoran']}".replace(" ", "+")
                maps_url = f"https://www.google.com/maps/search/?api=1&query={search_query}+terdekat"
                
                # Render sebagai link button
                st.markdown(f"[📍 Cari **{row['Restoran']}** Terdekat di Google Maps]({maps_url})", unsafe_allow_html=True)
    else:
        st.error("💔 Waduh, tidak ada makanan yang sama-sama disukai. Memang keras kepala dua-duanya!")
    
    st.write("---")
    if st.button("🔄 Mulai Pencarian Baru", use_container_width=True):
        st.session_state.step = 'input_mood'
        st.session_state.p1_likes = []
        st.session_state.p2_likes = []
        st.session_state.current_index = 0
        st.session_state.filtered_df = pd.DataFrame()
        st.rerun()
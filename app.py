# Bagian 1: Import Library
# =================================================================================
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import random
import matplotlib.pyplot as plt

# Bagian 2: Load dan Data Preprocessing
# =================================================================================
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('Textile_data2.txt.csv')
    except FileNotFoundError:
        st.error("File tidak ditemukan!")
        return None

    # Preprocessing
    if 'Item' in data.columns:
        data = data.drop_duplicates(subset='Item')
    
    base_required_cols = ['Item', 'Material', 'Season']
    optional_cols = ['Supplier']
    final_required_cols = base_required_cols + [col for col in optional_cols if col in data.columns]
    data = data.dropna(subset=final_required_cols)
    
    price_cols = ['Cost Price', 'Sale Price', 'MRP']
    for col in price_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

    return data

# Bagian 3: Pembuatan Fitur, Model, dan Evaluasi
# =================================================================================
@st.cache_data
def create_dummy_interactions(_data, num_users=100, max_items_per_user=8):
    if _data is None: return None
    unique_items = _data['Item'].unique()
    user_ids = [f'user_{i+1}' for i in range(num_users)]
    interactions = []
    for user in user_ids:
        num_items = random.randint(3, max_items_per_user)
        purchased_items = random.sample(list(unique_items), num_items)
        interactions.extend([(user, item, 1) for item in purchased_items])
    return pd.DataFrame(interactions, columns=['user_id', 'Item', 'interaction'])

@st.cache_resource
def build_similarity_model(_data, _interactions):
    if _data is None or _interactions is None: return None
    item_features = pd.get_dummies(_data[['Item', 'Material', 'Season']], columns=['Material', 'Season']).set_index('Item')
    item_user_matrix = _interactions.pivot_table(index='Item', columns='user_id', values='interaction', fill_value=0)
    combined_matrix = item_features.merge(item_user_matrix, left_index=True, right_index=True, how='left').fillna(0)
    cosine_sim = cosine_similarity(combined_matrix)
    similarity_df = pd.DataFrame(cosine_sim, index=combined_matrix.index, columns=combined_matrix.index)
    return similarity_df

def evaluate_model(similarity_matrix, data, k=5, num_samples=20):
    """Evaluasi model menggunakan precision"""
    if similarity_matrix is None or data is None:
        return 0.0, []
    
    # Ambil sampel acak untuk evaluasi
    sample_items = random.sample(list(similarity_matrix.index), min(num_samples, len(similarity_matrix.index)))
    precision_scores = []
    
    for item in sample_items:
        # Dapatkan rekomendasi
        sim_scores = similarity_matrix[item].sort_values(ascending=False)
        top_items = sim_scores.iloc[1:k+1].index
        
        # Dapatkan fitur item asli
        original_features = data[data['Item'] == item].iloc[0]
        
        # Hitung precision berdasarkan fitur yang sama
        correct = 0
        for rec_item in top_items:
            rec_features = data[data['Item'] == rec_item].iloc[0]
            # Hitung kecocokan fitur
            if original_features['Material'] == rec_features['Material']:
                correct += 0.5
            if original_features['Season'] == rec_features['Season']:
                correct += 0.5
        
        precision = correct / k
        precision_scores.append(precision)
    
    avg_precision = np.mean(precision_scores)
    return avg_precision, precision_scores

# Bagian 4: Fungsi untuk Mendapatkan Rekomendasi
# =================================================================================
def get_recommendations(item_name, similarity_matrix, data, top_n=10, season_filter="All"):
    if item_name not in similarity_matrix.index:
        st.warning("Item tidak ditemukan dalam database.")
        return pd.DataFrame() 

    sim_scores = similarity_matrix[item_name].sort_values(ascending=False)
    top_items = sim_scores.iloc[1:top_n*2+1] 
    recommended_items_info = data[data['Item'].isin(top_items.index)].copy()
    
    if season_filter != "All":
        recommended_items_info = recommended_items_info[recommended_items_info['Season'] == season_filter]

    recommended_items_info['Similarity Score'] = recommended_items_info['Item'].map(top_items)
    recommended_items_info = recommended_items_info.sort_values(by='Similarity Score', ascending=False)
    
    display_cols = ['Item']
    if 'Supplier' in data.columns: display_cols.append('Supplier')
    display_cols.extend(['Material', 'Season', 'Sale Price', 'Similarity Score'])
    
    existing_cols = [col for col in display_cols if col in recommended_items_info.columns]
    
    return recommended_items_info[existing_cols].drop_duplicates(subset=['Item']).head(5).reset_index(drop=True)

# Bagian 5: Antarmuka Aplikasi Streamlit dengan Tampilan Akurasi
# =================================================================================
def main():
    st.set_page_config(page_title="Rekomendasi Tekstil", layout="wide")
    st.title("Sistem Rekomendasi Produk Tekstil 🧵")
    st.write("Dapatkan rekomendasi produk berdasarkan kemiripan material, musim, dan pola pembelian pengguna lain (Hybrid Model).")

    data = load_data()
    
    if data is not None:
        interactions = create_dummy_interactions(data)
        similarity_matrix = build_similarity_model(data, interactions)
        
        # Evaluasi model
        avg_precision, precision_scores = evaluate_model(similarity_matrix, data)
        
        # Tampilkan metrik akurasi di sidebar
        st.sidebar.header("Evaluasi Model")
        st.sidebar.metric("Akurasi Model (Precision)", f"{avg_precision:.1%}")
        st.sidebar.caption("""
        **Penjelasan Metrik:**
        Precision mengukur seberapa akurat rekomendasi dengan menghitung proporsi fitur yang cocok 
        (material dan musim) dalam 5 rekomendasi teratas.
        """)
        
        # Visualisasi distribusi skor akurasi
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.hist(precision_scores, bins=10, color='skyblue', edgecolor='black')
        ax.set_title('Distribusi Skor Akurasi')
        ax.set_xlabel('Skor Akurasi')
        ax.set_ylabel('Frekuensi')
        st.sidebar.pyplot(fig)
        
        st.sidebar.header("Pilih Produk dan Filter")
        item_list = sorted(data['Item'].unique())
        selected_item = st.sidebar.selectbox("Pilih produk yang Anda sukai:", item_list, index=0)

        season_list = ["All"] + sorted(data['Season'].unique().tolist())
        selected_season = st.sidebar.selectbox("Filter rekomendasi berdasarkan musim:", season_list)
        
        if selected_item:
            st.sidebar.markdown("---")
            st.sidebar.subheader("Detail Produk Pilihan:")
            item_details_df = data[data['Item'] == selected_item]
            if not item_details_df.empty:
                item_details = item_details_df.iloc[0]
                st.sidebar.markdown(f"Nama: `{item_details['Item']}`")
                if 'Supplier' in item_details: st.sidebar.markdown(f"Supplier: {item_details['Supplier']}")
                st.sidebar.markdown(f"Material: {item_details['Material']}")
                st.sidebar.markdown(f"Musim: {item_details['Season']}")
                if 'Sale Price' in item_details: st.sidebar.markdown(f"Harga Jual: Rp {item_details['Sale Price']:,.0f}")

        if st.sidebar.button("Dapatkan Rekomendasi", type="primary"):
            if selected_item and similarity_matrix is not None:
                with st.spinner('Menganalisis dan mencari produk serupa...'):
                    recommendations = get_recommendations(selected_item, similarity_matrix, data, season_filter=selected_season)
                
                st.subheader(f"Berikut adalah rekomendasi produk yang mirip dengan ({selected_item}):")
                if selected_season != "All": st.info(f"Hasil disaring untuk musim: ({selected_season})")

                if recommendations.empty:
                    st.warning(f"Tidak ada rekomendasi yang ditemukan untuk musim '({selected_season})'. Coba pilih musim lain atau 'All'.")
                else:
                    # Mengembalikan tampilan ke format tabel
                    if 'Sale Price' in recommendations.columns:
                        recommendations['Sale Price'] = recommendations['Sale Price'].apply(lambda x: f"Rp {x:,.0f}")
                    if 'Similarity Score' in recommendations.columns:
                        recommendations['Similarity Score'] = recommendations['Similarity Score'].apply(lambda x: f"{x:.2%}")
                    
                    st.dataframe(recommendations, use_container_width=True)
                    
                    # Tampilkan penjelasan akurasi
                    st.markdown("---")
                    st.subheader("Evaluasi Rekomendasi")
                    st.info(f"""
                    **Akurasi Model**: {avg_precision:.1%}
                    
                    Skor akurasi ini mengukur seberapa baik model merekomendasikan produk dengan karakteristik serupa 
                    (material dan musim yang sama) berdasarkan sampel acak dari katalog produk.
                    """)
            else:
                st.error("Gagal mendapatkan rekomendasi. Periksa apakah data dan model berhasil dimuat.")

if __name__ == "__main__":
    main()
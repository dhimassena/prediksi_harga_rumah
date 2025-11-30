import streamlit as st
import pandas as pd
import joblib
from babel.numbers import format_currency

st.set_page_config(page_title='Prediksi Harga Rumah', layout='centered')
st.title('Aplikasi Prediksi Harga Rumah')

# @st.cache_resource
def load_assets():
  try:
    model = joblib.load("models/random_forest_regressor_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    feature_scaler = joblib.load("models/feature_scaler.pkl")
    price_scaler = joblib.load("models/price_scaler.pkl")
    return model, feature_columns, feature_scaler, price_scaler
  except:
    return None, None, None, None

model, feature_columns, feature_scaler, price_scaler = load_assets()

if model is None:
  st.error("Gagal Loading model")
else:
  st.markdown("""
  Masukkan detail property di bawah ini untuk mendapatkan prediksi harga.
  Aplikasi ini menggunakan model machine learning untuk prediksi harga.
  """)

  with st.form("prediction_form"):
    st.header("Masukkan detail property")

    col1, col2 = st.columns(2)
    with col1:
      area = st.number_input("Luas Tanah (m2)", min_value=30.0, max_value=1000.0,
                             value=120.0, step=10.0)
      bedrooms = st.number_input("Banyak Kamar Tidur", min_value=1, max_value=10,
                             value=3, step=1)
      garage = st.number_input("Banyak Garasi", min_value=0, max_value=5,
                             value=1, step=1)
      
    with col2:
      building_area = st.number_input("Luas Bangunan (m2)", min_value=30.0, max_value=800.0,
                             value=90.0, step=10.0)
      bathrooms = st.number_input("Banyak Kamar Mandi", min_value=1, max_value=10,
                             value=8, step=1)
      city = st.selectbox("Kota", ("Jakarta Selatan", "Jakarta Timur",
                                   "Jakarta Barat", "Bogor", "Bekasi", "Tangerang", "Tangerang Selatan"))
    
    submit_button = st.form_submit_button(label="Prediksi")

  if submit_button:
    try:
      input_data = {
          'area': [area],
          'building_area': [building_area],
          'bedrooms': [bedrooms],
          'bathrooms': [bathrooms],
          'garage': [garage],
          'city': [city],
      }

      input_df = pd.DataFrame(input_data)

      input_df[['area', 'building_area']] = feature_scaler.transform(input_df[['area', 'building_area']])

      input_df = pd.get_dummies(input_df, columns=['city', 'bedrooms', 'bathrooms', 'garage'],
                                prefix=['City', 'Bedroom', 'Bathroom', 'Garage'])
      
      input_processed = input_df.reindex(columns=feature_columns, fill_value=0)

      scaled_pred = model.predict(input_processed)
      original_price = price_scaler.inverse_transform(scaled_pred.reshape(-1, 1))[0][0] * 1000000

      original_price = format_currency(original_price, "IDR", locale="id_ID")

      st.success("Prediksi Berhasil")
      st.metric(
          label="Estimasi Prediksi", value=original_price
      )
    except Exception as e:
      st.error(f"Terjadi Kesalahan: {e}")

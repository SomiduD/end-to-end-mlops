import streamlit as st
import requests

# 1. Configure the page settings
st.set_page_config(
    page_title="Weather Predictor AI",
    page_icon="🌤️",
    layout="centered"
)

# 2. Define the URL of your FastAPI backend
# If you deploy this to the cloud, you will change this URL to your live backend URL
API_URL = "http://127.0.0.1:8000/predict"

# 3. Build the User Interface
st.title("🌤️ Temperature Predictor AI")
st.markdown("""
Welcome to the Machine Learning Weather Predictor! 
Enter the current wind conditions below, and our trained Random Forest model will predict the temperature.
""")

st.divider()

# 4. Create an input form
# Using a form prevents the app from sending a request every time a user drags the slider
with st.form("prediction_form"):
    st.subheader("Input Weather Conditions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # We use a slider for windspeed, allowing values between 0 and 100
        windspeed = st.slider(
            "Windspeed (km/h)", 
            min_value=0.0, 
            max_value=100.0, 
            value=15.5,
            step=0.5,
            help="The current speed of the wind."
        )
        
    with col2:
        # Wind direction is usually measured in degrees (0 to 360)
        winddirection = st.number_input(
            "Wind Direction (degrees)", 
            min_value=0.0, 
            max_value=360.0, 
            value=180.0,
            help="The direction the wind is blowing from (0 = North, 90 = East, 180 = South, 270 = West)."
        )
        
    # The submit button triggers the API call
    submit_button = st.form_submit_button("Predict Temperature 🚀")

# 5. Handle the API request when the user clicks the button
if submit_button:
    # Prepare the data exactly as the FastAPI backend expects it (defined in WeatherInput)
    payload = {
        "windspeed": windspeed,
        "winddirection": winddirection
    }
    
    # Show a loading spinner while waiting for the backend
    with st.spinner("Analyzing weather patterns..."):
        try:
            # Make a POST request to the FastAPI backend
            response = requests.post(API_URL, json=payload)
            
            # If the request was successful (Status Code 200)
            if response.status_code == 200:
                result = response.json()
                predicted_temp = result.get("predicted_temperature")
                unit = result.get("unit")
                
                # Display the result beautifully
                st.success("Prediction complete!")
                st.metric(
                    label="Predicted Temperature", 
                    value=f"{predicted_temp} °{unit[0]}" # Formats as " °C"
                )
                
            else:
                # If the backend returned an error (e.g., model not loaded)
                st.error(f"Backend Error: {response.status_code}")
                st.write(response.json())
                
        except requests.exceptions.ConnectionError:
            # If the backend is not running at all
            st.error("🚨 Connection Error: Could not reach the FastAPI backend.")
            st.info("Make sure you are running `uvicorn app:app --reload` in a separate terminal!")
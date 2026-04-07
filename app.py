from flask import Flask, render_template, request
import pandas as pd
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# --- AI Model Training Function ---
def train_model():
    # Saari Youtube CSV files ko dhoondna
    all_files = glob.glob("Youtube*.csv")
    if not all_files:
        return None, None

    li = []
    for filename in all_files:
        df = pd.read_csv(filename)
        li.append(df)
    
    df_final = pd.concat(li, axis=0, ignore_index=True)
    
    # N-Gram (1,2) taake "Click here" jaise phrases pehchan sakay
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    X = tfidf.fit_transform(df_final['CONTENT'])
    y = df_final['CLASS']
    
    model = MultinomialNB()
    model.fit(X, y)
    print(f"✅ Model Trained on {len(df_final)} rows!")
    return model, tfidf

# Global Model & Vectorizer
ai_model, vectorizer = train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST' and ai_model is not None:
        user_comment = request.form['comment']
        
        # Vectorization
        vect = vectorizer.transform([user_comment])
        prediction = ai_model.predict(vect)
        
        # Result string (Ye words index.html ki CSS se match karte hain)
        result = "SPAM DETECTED" if prediction[0] == 1 else "SAFE COMMENT"
        
        return render_template('index.html', 
                               prediction_text=result, 
                               original_text=user_comment)
    return "Error: Model not loaded."

if __name__ == "__main__":
    # Port 8080 use kar rahe hain
    app.run(debug=True, port=8080)
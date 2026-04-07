import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# 1. Data Load Karna
# Yaad rahe: 'Youtube01-Psy.csv' usi folder mein honi chahiye jahan ye python file hai
try:
    data = pd.read_csv('Youtube01-Psy.csv')
    print("Dataset kamyabi se load ho gaya hai!")
except FileNotFoundError:
    print("Ghalti: CSV file nahi mili. Check karein ke file ka naam sahi hai?")

# 2. Data ko Prepare Karna
df = data[['CONTENT', 'CLASS']] # CONTENT mein message hai, CLASS mein 0 (Ham) ya 1 (Spam)
X = df['CONTENT']
y = df['CLASS']

# 3. Text ko Numbers mein badalna (Vectorization)
tfidf = TfidfVectorizer(stop_words='english')
X_vectorized = tfidf.fit_transform(X)

# 4. Model Train Karna
model = MultinomialNB()
model.fit(X_vectorized, y)
print("Mubarak ho! Aapka AI Model train ho gaya hai.\n")

# 5. Testing (Apni marzi ka comment check karein)
def check_comment(my_text):
    vector = tfidf.transform([my_text])
    result = model.predict(vector)
    if result[0] == 1:
        return "⚠️ SPAM detected!"
    else:
        return "✅ Ye sahi comment hai (LEGITIMATE)."

# Ab check karte hain:
print("Test 1:", check_comment("Subscribe to my channel for free money!!!"))
print("Test 2:", check_comment("This video is very helpful, thanks for sharing."))
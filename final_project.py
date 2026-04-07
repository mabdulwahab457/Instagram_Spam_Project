import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# --- STEP 1: Saari CSV Files ko Combine Karna ---
print("Step 1: Data load ho raha hai...")
path = './' # Jahan aapki 5 files pari hain
all_files = glob.glob(path + "Youtube*.csv")

li = []
for filename in all_files:
    df = pd.read_csv(filename, index_col=None, header=0)
    li.append(df)

# Saara data ek bari table (DataFrame) mein dal diya
df_final = pd.concat(li, axis=0, ignore_index=True)
print(f"Total Comments loaded: {len(df_final)}")

# --- STEP 2: Text Cleaning & Vectorization (The Brain) ---
# ngram_range=(1,2) ka matlab hai single words aur phrases dono check honge
tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
X = tfidf.fit_transform(df_final['CONTENT'])
y = df_final['CLASS']

# Data ko train aur test mein divide karna (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- STEP 3: Model Training (Naive Bayes) ---
print("Step 2: AI Model train ho raha hai...")
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy check karna
y_pred = model.predict(X_test)
score = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {score * 100:.2f}%")

# --- STEP 4: Prediction Function (Check karne ke liye) ---
def detect_spam(comment):
    # User ke comment ko numbers mein badalna
    vectorized_comment = tfidf.transform([comment])
    prediction = model.predict(vectorized_comment)
    
    if prediction[0] == 1:
        return "⚠️ SPAM / BOT COMMENT"
    else:
        return "✅ LEGITIMATE COMMENT"

# --- STEP 5: Testing Menu ---
print("\n--- Instagram Spam Detector Ready ---")
while True:
    user_input = input("\nCheck karne ke liye comment likhein (ya 'exit' likhein band karne ke liye): ")
    if user_input.lower() == 'exit':
        break
    
    result = detect_spam(user_input)
    print(f"Result: {result}")
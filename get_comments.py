import instaloader
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- PART 1: AI Model Tayar Karna (Jo aapne pehle kiya) ---
# Hum pehle model ko train karenge taake wo pehchan sakay
data = pd.read_csv('Youtube01-Psy.csv') 
tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(data['CONTENT'])
y = data['CLASS']

model = MultinomialNB()
model.fit(X, y)
print("AI Model Tayar Hai! Ab Instagram se comments uthate hain...\n")

# --- PART 2: Instagram Scraping Logic ---
L = instaloader.Instaloader()

# Yahan wo shortcode likhein jo Instagram post ke URL mein hota hai
# Example: https://www.instagram.com/p/CXYZ123/ -> Shortcode hai 'CXYZ123'
shortcode = input("Instagram Post ka Shortcode enter karein: ")

try:
    post = instaloader.Post.from_shortcode(L.context, shortcode)
    print(f"Post Owner: {post.owner_username}")
    print("-" * 30)

    # Har comment ko bari bari check karna
    for comment in post.get_comments():
        comment_text = comment.text
        
        # AI se check karwana
        vector = tfidf.transform([comment_text])
        prediction = model.predict(vector)
        
        status = "⚠️ SPAM" if prediction[0] == 1 else "✅ OK"
        
        print(f"[{status}] {comment.owner_username}: {comment_text}")

except Exception as e:
    print(f"Ghalti hui: {e}")
    print("Tip: Agar 'Login Required' aaye toh aapko Instaloader mein login karna parega.")
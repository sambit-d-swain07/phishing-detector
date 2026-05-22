import pandas as pd
import numpy as np
import os
import re
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

def generate_synthetic_data(samples=2500):
    """Generates a synthetic dataset for phishing email detection."""
    print(f"Generating {samples} synthetic email samples...")
    
    phishing_keywords = ['verify', 'account', 'suspended', 'click', 'urgent', 'winner', 'login', 'security', 'update', 'banking', 'prize', 'limited', 'immediate', 'action', 'password', 'confirm', 'unusual', 'activity']
    safe_keywords = ['meeting', 'report', 'project', 'discussion', 'lunch', 'schedule', 'update', 'team', 'feedback', 'invoice', 'attachment', 'hello', 'regards', 'thanks', 'tomorrow', 'agenda', 'notes']
    
    suspicious_tlds = ['.xyz', '.tk', '.ru', '.top', '.win', '.bit', '.click']
    common_tlds = ['.com', '.org', '.net', '.edu', '.gov']
    
    data = []
    
    for _ in range(samples // 2):
        # --- Generate Phishing Sample ---
        kw = np.random.choice(phishing_keywords)
        subject = f"URGENT: {kw.capitalize()} your account security"
        
        url_tld = np.random.choice(suspicious_tlds)
        url = f"http://secure-login-{np.random.randint(1000, 9999)}{url_tld}/verify-account"
        
        body = f"Dear valued customer,\n\nOur systems detected unusual activity on your account. " \
               f"To prevent suspension, you must {kw} your identity immediately. " \
               f"Please click the link below to login:\n\n{url}\n\n" \
               f"If you do not take action within 24 hours, your account will be permanently blocked.\n\n" \
               f"Thank you,\nAccount Security Team"
        
        if np.random.random() > 0.5:
            body += " !!! ACTION REQUIRED NOW !!!"
            
        data.append({
            'subject': subject, 
            'body': body, 
            'label': 'Phishing',
            'sender_domain': f"security-alert-{np.random.randint(1,100)}.xyz",
            'display_name': "Official Bank Support"
        })
        
        # --- Generate Safe Sample ---
        kw = np.random.choice(safe_keywords)
        subject = f"Re: {kw.capitalize()} for our {np.random.choice(['weekly', 'monthly', 'quarterly'])} review"
        
        body = f"Hi everyone,\n\nI've shared the {kw} document for our meeting tomorrow. " \
               f"Please take a look and provide your feedback before the call. " \
               f"You can access it on our internal portal: https://company-internal.com/docs/{np.random.randint(1000, 9999)}\n\n" \
               f"Best regards,\n{np.random.choice(['Alice', 'Bob', 'Charlie', 'David'])}"
        
        data.append({
            'subject': subject, 
            'body': body, 
            'label': 'Safe',
            'sender_domain': f"{np.random.choice(['gmail.com', 'outlook.com', 'company.com'])}",
            'display_name': f"{np.random.choice(['Alice', 'Bob', 'Charlie', 'David'])}"
        })
        
    df = pd.DataFrame(data)
    # Shuffle
    df = df.sample(frac=1).reset_index(drop=True)
    return df

def extract_features_from_row(row):
    """Extracts features from a single email record."""
    text = (str(row['subject']) + " " + str(row['body'])).lower()
    features = {}
    
    # URL-based features
    urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
    features['url_count'] = len(urls)
    features['has_ip_url'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', text) else 0
    features['url_length_avg'] = np.mean([len(u) for u in urls]) if urls else 0
    
    suspicious_tlds = ['.xyz', '.tk', '.ru', '.top', '.win', '.bit', '.click']
    features['suspicious_tld_count'] = sum(1 for u in urls if any(tld in u for tld in suspicious_tlds))
    
    shorteners = ['bit.ly', 'goo.gl', 't.co', 'tinyurl.com', 'is.gd', 'buff.ly']
    features['url_shortener_count'] = sum(1 for u in urls if any(s in u for s in shorteners))
    
    # Keyword & Text features
    urgency_words = ['verify', 'account', 'suspended', 'click', 'urgent', 'winner', 'immediate', 'action', 'password', 'login', 'security', 'activity']
    features['urgency_word_count'] = sum(1 for word in urgency_words if word in text)
    features['has_html'] = 1 if re.search(r'<[^>]+>', text) else 0
    features['exclamation_count'] = text.count('!')
    
    # Sender features (simulated based on dataframe columns)
    domain = str(row.get('sender_domain', '')).lower()
    display_name = str(row.get('display_name', '')).lower()
    
    features['free_provider_marker'] = 1 if any(prov in domain for prov in ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com']) else 0
    
    # Domain mismatch simulation (if display name implies "official" but domain is random/free)
    official_keywords = ['bank', 'security', 'support', 'official', 'admin']
    is_display_official = any(okw in display_name for okw in official_keywords)
    is_domain_official = any(okw in domain for okw in official_keywords)
    features['domain_mismatch'] = 1 if (is_display_official and not is_domain_official) else 0
    
    # Simulated domain age (random value for training, in reality would come from WHOIS)
    if 'xyz' in domain or 'tk' in domain:
        features['simulated_domain_age_days'] = np.random.randint(1, 30)
    else:
        features['simulated_domain_age_days'] = np.random.randint(365, 5000)
        
    return features

def train_model():
    # 1. Generate/Load Data
    df = generate_synthetic_data(3000)
    
    # 2. Feature Extraction (Custom)
    print("Extracting custom features...")
    custom_features_list = df.apply(extract_features_from_row, axis=1).tolist()
    X_custom = pd.DataFrame(custom_features_list)
    
    # 3. Text Vectorization (TF-IDF)
    print("Vectorizing text with TF-IDF...")
    df['full_text'] = df['subject'] + " " + df['body']
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_tfidf = vectorizer.fit_transform(df['full_text'])
    X_tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=vectorizer.get_feature_names_out())
    
    # Combine
    X = pd.concat([X_custom, X_tfidf_df], axis=1)
    y = df['label'].map({'Phishing': 1, 'Safe': 0})
    
    # 4. Split and Stratify
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # 5. Train and Compare Models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Naive Bayes': MultinomialNB()
    }
    
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f}")
        
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        print(f"Test Accuracy: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_model = model
            best_model_name = name
            
    print(f"\nSelected Best Model: {best_model_name}")
    
    # 6. Evaluation Output
    y_pred = best_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))
    
    # Confusion Matrix
    os.makedirs('model', exist_ok=True)
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Safe', 'Phishing'], yticklabels=['Safe', 'Phishing'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('model/confusion_matrix.png')
    
    # Feature Importance
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_names = X.columns
        feat_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(20)
        
        plt.figure(figsize=(10, 8))
        feat_importances.plot(kind='barh')
        plt.title('Top 20 Feature Importances')
        plt.tight_layout()
        plt.savefig('model/feature_importance.png')
    
    # 7. Save Artifacts
    print("\nSaving artifacts to model/ directory...")
    joblib.dump(best_model, 'model/phishing_model.pkl')
    joblib.dump(vectorizer, 'model/vectorizer.pkl')
    joblib.dump(X.columns.tolist(), 'model/feature_columns.pkl')
    print("Training complete!")

if __name__ == "__main__":
    train_model()

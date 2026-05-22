import joblib
import pandas as pd
import numpy as np
import re
import os

def load_artifacts():
    """Loads the trained model, vectorizer, and feature columns."""
    try:
        model = joblib.load('model/phishing_model.pkl')
        vectorizer = joblib.load('model/vectorizer.pkl')
        feature_columns = joblib.load('model/feature_columns.pkl')
        return model, vectorizer, feature_columns
    except FileNotFoundError:
        return None, None, None

def extract_features_from_text(text):
    """Extracts features from raw text for prediction."""
    text_lower = text.lower()
    features = {}
    reasons = []
    
    # 1. URL Features
    urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
    features['url_count'] = len(urls)
    if len(urls) >= 3:
        reasons.append(f"{len(urls)} URLs detected (multiple URLs are often suspicious)")
        
    has_ip = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', text) else 0
    features['has_ip_url'] = has_ip
    if has_ip:
        reasons.append("IP-based URL detected (e.g., http://192.168.1.1/...)")
        
    features['url_length_avg'] = np.mean([len(u) for u in urls]) if urls else 0
    
    suspicious_tlds = ['.xyz', '.tk', '.ru', '.top', '.win', '.bit', '.click']
    susp_tld_count = sum(1 for u in urls if any(tld in u for tld in suspicious_tlds))
    features['suspicious_tld_count'] = susp_tld_count
    if susp_tld_count > 0:
        reasons.append(f"Suspicious TLDs detected in URLs (e.g., .xyz, .tk)")
    
    shorteners = ['bit.ly', 'goo.gl', 't.co', 'tinyurl.com', 'is.gd', 'buff.ly']
    shortener_count = sum(1 for u in urls if any(s in u for s in shorteners))
    features['url_shortener_count'] = shortener_count
    if shortener_count > 0:
        reasons.append("URL shorteners detected (e.g., bit.ly)")
    
    # 2. Keyword Features
    urgency_words = ['verify', 'account', 'suspended', 'click', 'urgent', 'winner', 'immediate', 'action', 'password', 'login', 'security', 'activity']
    found_urgency = [word for word in urgency_words if word in text_lower]
    features['urgency_word_count'] = len(found_urgency)
    if found_urgency:
        reasons.append(f"Contains urgency keywords: {', '.join(found_urgency[:3])}")
    
    features['has_html'] = 1 if re.search(r'<[^>]+>', text) else 0
    
    exclamations = text.count('!')
    features['exclamation_count'] = exclamations
    if exclamations > 3:
        reasons.append("Excessive exclamation marks found")
    
    # 3. Simulated/Extracted Sender Features
    # Try to find email patterns
    emails = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    domain = emails[0].split('@')[1] if emails else ""
    
    free_providers = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com']
    features['free_provider_marker'] = 1 if any(prov in domain for prov in free_providers) else 0
    if features['free_provider_marker']:
        reasons.append("Sender domain suggests a free email provider")
        
    # Mismatch check (Display Name vs Domain)
    # We look for "From: Name <email@domain.com>" pattern
    mismatch = 0
    match = re.search(r'From:\s*([^<]+)<([^>]+)>', text, re.IGNORECASE)
    if match:
        display_name = match.group(1).lower()
        sender_email = match.group(2).lower()
        official_keywords = ['bank', 'security', 'support', 'official', 'admin']
        if any(okw in display_name for okw in official_keywords) and not any(okw in sender_email for okw in official_keywords):
            mismatch = 1
            reasons.append("Mismatch between Display Name and sender domain detected")
    features['domain_mismatch'] = mismatch
    
    # Domain age simulation (In production this would be an API call)
    if any(tld in domain for tld in suspicious_tlds):
        features['simulated_domain_age_days'] = 15 # New domain
        reasons.append("Sender domain appears to be very recent")
    else:
        features['simulated_domain_age_days'] = 1000 # Established domain
        
    return features, reasons

def predict_email(text):
    """Predicts if an email is phishing or safe."""
    if not text or len(text.strip()) < 10:
        return {
            "label": "Unknown",
            "confidence": 0.0,
            "reasons": ["Text too short for reliable analysis"],
            "extracted_text_preview": text[:300] if text else ""
        }

    model, vectorizer, feature_columns = load_artifacts()
    
    if model is None:
        return {
            "label": "Error",
            "confidence": 0.0,
            "reasons": ["Model files not found. Run training script first."],
            "extracted_text_preview": text[:300]
        }

    # 1. Extract Custom Features
    custom_feat_dict, reasons = extract_features_from_text(text)
    
    # 2. TF-IDF Vectorization
    tfidf_feat = vectorizer.transform([text])
    tfidf_df = pd.DataFrame(tfidf_feat.toarray(), columns=vectorizer.get_feature_names_out())
    
    # 3. Combine and Align
    custom_df = pd.DataFrame([custom_feat_dict])
    X = pd.concat([custom_df, tfidf_df], axis=1)
    
    # Ensure columns match training exactly
    X = X.reindex(columns=feature_columns, fill_value=0)
    
    # 4. Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    label = "Phishing" if prediction == 1 else "Safe"
    confidence = probabilities[1] if prediction == 1 else probabilities[0]
    
    # Final confidence adjustment based on strong indicators if needed, 
    # but here we trust the model's proba
    
    return {
        "label": label,
        "confidence": round(float(confidence) * 100, 2),
        "reasons": reasons if reasons else ["No immediate suspicious patterns found"],
        "extracted_text_preview": text[:300].strip() + ("..." if len(text) > 300 else "")
    }

if __name__ == "__main__":
    # Inline test cases
    test_emails = [
        "From: Bank Support <security-alert-99@random-site.xyz>\nSubject: URGENT: Verify your account\nPlease click here: http://bit.ly/fake-login to verify your identity. Action required immediately !!!",
        "From: Alice <alice@company.com>\nSubject: Lunch meeting tomorrow\nHi Bob, are we still on for lunch at 12? I'll bring the project report."
    ]
    
    print("Running sample predictions...")
    for email in test_emails:
        res = predict_email(email)
        print(f"\nEmail Preview: {email[:60]}...")
        print(f"Result: {res['label']} ({res['confidence']}%)")
        print(f"Reasons: {res['reasons']}")

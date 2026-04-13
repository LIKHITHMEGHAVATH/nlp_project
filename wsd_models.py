import nltk
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import LabelEncoder
import numpy as np

class SimpleLesk:
    """
    Knowledge-based baseline using the Lesk algorithm.
    """
    def disambiguate(self, sentence, target_word, target_index):
        # NLTK's built-in lesk implementation
        return lesk(sentence, target_word, pos=None)

class SupervisedWSD:
    """
    Supervised model using a Random Forest classifier.
    """
    def __init__(self):
        self.vectorizer = DictVectorizer()
        self.label_encoder = LabelEncoder()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False

    def train(self, features_list, labels_list):
        """
        Train the model on a list of feature dicts and synset labels.
        """
        X = self.vectorizer.fit_transform(features_list)
        y = self.label_encoder.fit_transform([str(l) for l in labels_list])
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, feature_dict):
        if not self.is_trained:
            return None
        
        X = self.vectorizer.transform([feature_dict])
        y_pred = self.model.predict(X)[0]
        
        # Decode label back to synset ID string
        label_str = self.label_encoder.inverse_transform([y_pred])[0]
        # Convert string back to Synset if possible
        try:
            # Synset('name') format
            if "Synset('" in label_str:
                synset_id = label_str.split("'")[1]
                return wn.synset(synset_id)
            return wn.synset(label_str)
        except:
            return label_str

class WSDSystem:
    """
    Main system that integrates features and models.
    """
    def __init__(self):
        self.lesk = SimpleLesk()
        self.supervised = SupervisedWSD()

    def evaluate_lesk(self, test_data):
        correct = 0
        total = len(test_data)
        for item in test_data:
            prediction = self.lesk.disambiguate(item['sentence'], item['target_word'], item['target_index'])
            if prediction == item['synset']:
                correct += 1
        return correct / total if total > 0 else 0

if __name__ == "__main__":
    # Small test
    from features import FeatureExtractor
    from data_loader import SemCorLoader
    
    loader = SemCorLoader()
    extractor = FeatureExtractor()
    
    print("Fetching training data for 'line'...")
    data = loader.get_labeled_data(target_word='line', limit=100)
    
    if len(data) < 10:
        print("Not enough data for 'line', trying 'bank'...")
        data = loader.get_labeled_data(target_word='bank', limit=100)

    # Split
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    test_data = data[split_idx:]
    
    # Extraction
    train_feats = [extractor.extract(d['sentence'], d['target_index']) for d in train_data]
    train_labels = [d['synset'] for d in train_data]
    
    test_feats = [extractor.extract(d['sentence'], d['target_index']) for d in test_data]
    test_labels = [d['synset'] for d in test_data]
    
    # Models
    system = WSDSystem()
    print(f"Training Supervised Model on {len(train_data)} samples...")
    system.supervised.train(train_feats, train_labels)
    
    # Eval
    lesk_acc = system.evaluate_lesk(test_data)
    
    sup_correct = 0
    for i, f in enumerate(test_feats):
        p = system.supervised.predict(f)
        if p == test_labels[i]:
            sup_correct += 1
    sup_acc = sup_correct / len(test_data) if len(test_data) > 0 else 0
    
    print(f"Lesk Accuracy: {lesk_acc:.2%}")
    print(f"Supervised Accuracy: {sup_acc:.2%}")

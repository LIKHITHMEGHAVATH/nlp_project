import joblib
import os
from data_loader import SemCorLoader
from features import FeatureExtractor
from wsd_models import WSDSystem, SupervisedWSD
from nltk.corpus import wordnet as wn

MODEL_PATH = 'wsd_model.joblib'
VECTORIZER_PATH = 'vectorizer.joblib'
ENCODER_PATH = 'encoder.joblib'

class PersistenceManager:
    """
    Handles saving and loading of the trained WSD models.
    """
    def __init__(self):
        self.extractor = FeatureExtractor()
        self.system = WSDSystem()

    def train_and_save(self, target_words=['bank', 'line', 'interest', 'point', 'case'], limit_per_word=100):
        """
        Trains a multi-word supervised model and saves it.
        """
        loader = SemCorLoader()
        all_features = []
        all_labels = []

        print(f"Training persistent model on: {', '.join(target_words)}...")
        
        for word in target_words:
            data = loader.get_labeled_data(target_word=word, limit=limit_per_word)
            for d in data:
                feats = self.extractor.extract(d['sentence'], d['target_index'])
                all_features.append(feats)
                all_labels.append(str(d['synset']))

        if not all_features:
            print("No data found to train model.")
            return False

        # Train the supervised model
        self.system.supervised.train(all_features, all_labels)

        # Save components
        joblib.dump(self.system.supervised.model, MODEL_PATH)
        joblib.dump(self.system.supervised.vectorizer, VECTORIZER_PATH)
        joblib.dump(self.system.supervised.label_encoder, ENCODER_PATH)
        
        print(f"Model saved successfully to {MODEL_PATH}")
        return True

    def load_model(self):
        """
        Loads the saved model into the WSD system.
        """
        if os.path.exists(MODEL_PATH):
            self.system.supervised.model = joblib.load(MODEL_PATH)
            self.system.supervised.vectorizer = joblib.load(VECTORIZER_PATH)
            self.system.supervised.label_encoder = joblib.load(ENCODER_PATH)
            self.system.supervised.is_trained = True
            return True
        return False

    def get_synset_info(self, synset):
        """
        Helper to get displayable info for a synset.
        """
        if not synset:
            return None
        return {
            'name': synset.name(),
            'definition': synset.definition(),
            'examples': synset.examples(),
            'pos': synset.pos()
        }

if __name__ == "__main__":
    pm = PersistenceManager()
    pm.train_and_save()

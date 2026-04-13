import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

class FeatureExtractor:
    """
    Extracts contextual features for a target word in a sentence.
    """
    def __init__(self, window_size=2):
        self.window_size = window_size
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def extract(self, sentence, target_index):
        """
        Extract features for the word at target_index.
        
        Features:
        - Target word lowercase
        - POS tag of target
        - Window of surrounding words (lemmatized)
        - POS tags of surrounding words
        """
        # POS Tagging the whole sentence for accuracy
        pos_tags = nltk.pos_tag(sentence)
        
        target_token = sentence[target_index]
        target_pos = pos_tags[target_index][1]
        
        features = {
            'target_word': target_token.lower(),
            'target_pos': target_pos
        }
        
        # Local Window Features
        for offset in range(-self.window_size, self.window_size + 1):
            if offset == 0:
                continue
            
            idx = target_index + offset
            feat_prefix = f'window_{"prev" if offset < 0 else "next"}_{abs(offset)}'
            
            if 0 <= idx < len(sentence):
                word = sentence[idx].lower()
                pos = pos_tags[idx][1]
                
                # Lemma
                lemma = self.lemmatizer.lemmatize(word)
                
                features[f'{feat_prefix}_word'] = word
                features[f'{feat_prefix}_pos'] = pos
                features[f'{feat_prefix}_lemma'] = lemma
            else:
                # Padding
                features[f'{feat_prefix}_word'] = '<PAD>'
                features[f'{feat_prefix}_pos'] = '<PAD>'
                features[f'{feat_prefix}_lemma'] = '<PAD>'
                
        return features

if __name__ == "__main__":
    extractor = FeatureExtractor(window_size=2)
    sent = "The bank of the river is very beautiful.".split()
    target_idx = 1 # 'bank'
    feats = extractor.extract(sent, target_idx)
    import pprint
    pprint.pprint(feats)

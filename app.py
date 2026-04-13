from flask import Flask, render_template, request, jsonify
import nltk
from model_utils import PersistenceManager
from features import FeatureExtractor
from nltk.corpus import wordnet as wn

app = Flask(__name__)

# Initialize dependencies
pm = PersistenceManager()
extractor = FeatureExtractor()

# Load pretrained model
print("Loading WSD models...")
if not pm.load_model():
    print("Warning: Pretrained model not found. System will fallback to Lesk only.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Tokenizes the input sentence so the UI can build the interactive word selector.
    """
    data = request.json
    sentence = data.get('sentence', '')
    if not sentence:
        return jsonify({'error': 'No sentence provided'}), 400
    
    tokens = nltk.word_tokenize(sentence)
    return jsonify({'tokens': tokens})

@app.route('/api/disambiguate', methods=['POST'])
def disambiguate():
    """
    Predicts the sense of a specific word in context.
    """
    data = request.json
    sentence_tokens = data.get('tokens', [])
    target_idx = data.get('target_index', -1)
    
    if not sentence_tokens or target_idx < 0 or target_idx >= len(sentence_tokens):
        return jsonify({'error': 'Invalid request parameters'}), 400
    
    target_word = sentence_tokens[target_idx]
    
    # 1. Lesk Prediction
    p_lesk = pm.system.lesk.disambiguate(sentence_tokens, target_word, target_idx)
    lesk_info = pm.get_synset_info(p_lesk) if p_lesk else None
    
    # 2. Supervised Prediction
    feat_dict = extractor.extract(sentence_tokens, target_idx)
    p_sup = pm.system.supervised.predict(feat_dict)
    sup_info = pm.get_synset_info(p_sup) if p_sup else None
    
    # 3. Candidate Senses from WordNet (for the "Inventory" view)
    candidates = []
    for synset in wn.synsets(target_word):
        candidates.append(pm.get_synset_info(synset))

    return jsonify({
        'target_word': target_word,
        'lesk': lesk_info,
        'supervised': sup_info,
        'has_supervised': pm.system.supervised.is_trained,
        'candidates': candidates
    })

if __name__ == '__main__':
    # Ensure NLTK resources are available
    nltk.download('punkt')
    nltk.download('punkt_tab')
    app.run(debug=False, port=5002)

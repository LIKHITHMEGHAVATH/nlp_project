import nltk
from data_loader import SemCorLoader
from features import FeatureExtractor
from wsd_models import WSDSystem
from nltk.corpus import wordnet as wn
import time

def print_banner():
    print("\n" + "="*60)
    print(" WORD SENSE DISAMBIGUATION USING CONTEXTUAL FEATURES ")
    print("="*60 + "\n")

def run_experiment(target_words=['bank', 'line', 'point']):
    loader = SemCorLoader()
    extractor = FeatureExtractor(window_size=2)
    system = WSDSystem()

    print(f"Running experiments for words: {', '.join(target_words)}")
    print("-" * 60)
    print(f"{'Word':<10} | {'Samples':<8} | {'Lesk Acc':<10} | {'Supervised Acc':<15}")
    print("-" * 60)

    for word in target_words:
        # Get data
        data = loader.get_labeled_data(target_word=word, limit=200)
        if len(data) < 20:
            print(f"{word:<10} | {len(data):<8} | {'N/A':<10} | {'Too little data':<15}")
            continue

        # Split 80/20
        split_idx = int(0.8 * len(data))
        train_data = data[:split_idx]
        test_data = data[split_idx:]

        # Extract features
        train_feats = [extractor.extract(d['sentence'], d['target_index']) for d in train_data]
        train_labels = [d['synset'] for d in train_data]
        
        test_feats = [extractor.extract(d['sentence'], d['target_index']) for d in test_data]
        test_labels = [d['synset'] for d in test_data]

        # Train
        system.supervised.train(train_feats, train_labels)

        # Eval Lesk
        lesk_acc = system.evaluate_lesk(test_data)

        # Eval Supervised
        sup_correct = 0
        for i, f in enumerate(test_feats):
            p = system.supervised.predict(f)
            if p == test_labels[i]:
                sup_correct += 1
        sup_acc = sup_correct / len(test_data)

        print(f"{word:<10} | {len(data):<8} | {lesk_acc:>8.1%} | {sup_acc:>13.1%}")

def interactive_demo():
    print("\n--- Interactive Demo ---")
    system = WSDSystem()
    extractor = FeatureExtractor()
    loader = SemCorLoader()
    
    # Train on a broad set to have some general knowledge (e.g., 'interest')
    print("Initializing demo (training on 'interest')...")
    demo_data = loader.get_labeled_data(target_word='interest', limit=200)
    feats = [extractor.extract(d['sentence'], d['target_index']) for d in demo_data]
    labels = [d['synset'] for d in demo_data]
    system.supervised.train(feats, labels)

    while True:
        print("\nEnter a sentence with the word 'interest' (or type 'quit' to exit):")
        print("Example 1: The bank paid 5% interest on the savings account.")
        print("Example 2: She has a strong interest in classical music.")
        
        user_input = input("> ")
        if user_input.lower() == 'quit':
            break
            
        tokens = nltk.word_tokenize(user_input)
        try:
            target_idx = [i for i, t in enumerate(tokens) if t.lower() == 'interest'][0]
        except IndexError:
            print("Word 'interest' not found in sentence.")
            continue
            
        # Prediction
        f = extractor.extract(tokens, target_idx)
        p_sup = system.supervised.predict(f)
        p_lesk = system.lesk.disambiguate(tokens, 'interest', target_idx)
        
        print(f"\nResults for 'interest':")
        print(f"Lesk Predicted: {p_lesk}")
        if p_lesk: print(f"  Definition: {p_lesk.definition()}")
        
        print(f"Supervised Predicted: {p_sup}")
        if hasattr(p_sup, 'definition'): print(f"  Definition: {p_sup.definition()}")

if __name__ == "__main__":
    print_banner()
    try:
        run_experiment()
        # Only run interactive if we're in a terminal that supports it
        # In this task environment, we'll just do a mock test
        print("\n--- Mock Test ---")
        loader = SemCorLoader()
        extractor = FeatureExtractor()
        system = WSDSystem()
        
        # Quick train for demo
        demo_data = loader.get_labeled_data(target_word='interest', limit=50)
        train_feats = [extractor.extract(d['sentence'], d['target_index']) for d in demo_data]
        train_labels = [d['synset'] for d in demo_data]
        system.supervised.train(train_feats, train_labels)
        
        test_sent = "The bank paid interest on the savings account.".split()
        target_idx = 3 # index of 'interest'
        print(f"Testing sentence: {' '.join(test_sent)}")
        f = extractor.extract(test_sent, target_idx)
        p = system.supervised.predict(f)
        print(f"Predicted Sense: {p}")
        if hasattr(p, 'definition'): print(f"Definition: {p.definition()}")
        
    except Exception as e:
        print(f"Error during execution: {e}")


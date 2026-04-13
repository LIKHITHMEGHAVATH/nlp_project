import nltk
from nltk.corpus import semcor
from nltk.corpus import wordnet as wn
from tqdm import tqdm

class SemCorLoader:
    """
    Utility class to load and parse the SemCor dataset for WSD.
    """
    def __init__(self):
        try:
            # Ensure necessary corpora are available
            semcor.fileids()
        except LookupError:
            print("Downloading semcor...")
            nltk.download('semcor')
            nltk.download('wordnet')

    def get_labeled_data(self, target_word=None, limit=None):
        """
        Extract sentences, target word index, and correct synset.
        
        Args:
            target_word (str): If provided, only extract instances of this word.
            limit (int): Maximum number of instances to extract.
            
        Returns:
            list: A list of dicts containing {sentence, target_index, synset}
        """
        data = []
        tagged_sents = semcor.tagged_sents(tag='sem')
        
        count = 0
        for sent in tqdm(tagged_sents, desc="Parsing SemCor"):
            tokens = []
            labeled_indices = []
            
            # Reconstruct the sentence and identify sense-tagged words
            for i, chunk in enumerate(sent):
                if isinstance(chunk, nltk.Tree):
                    # It's a tagged chunk (can be multiple words like 'take_place')
                    words = chunk.leaves()
                    start_idx = len(tokens)
                    tokens.extend(words)
                    
                    # Extract synset info
                    # label is usually a Lemma object
                    lemma = chunk.label()
                    if hasattr(lemma, 'synset'):
                        synset = lemma.synset()
                        # We tag all tokens in this chunk with this synset
                        for j in range(start_idx, len(tokens)):
                            labeled_indices.append((j, synset))
                else:
                    # It's a plain word list
                    tokens.extend(chunk)
            
            # Now filter or add to data
            for idx, synset in labeled_indices:
                word = tokens[idx].lower()
                if target_word and word != target_word.lower():
                    continue
                
                data.append({
                    'sentence': tokens,
                    'target_index': idx,
                    'target_word': word,
                    'synset': synset
                })
                count += 1
                
                if limit and count >= limit:
                    return data
                    
        return data

if __name__ == "__main__":
    loader = SemCorLoader()
    print("Example data for word 'bank':")
    samples = loader.get_labeled_data(target_word='bank', limit=5)
    for s in samples:
        print(f"Index: {s['target_index']} | Synset: {s['synset']} | Sent: {' '.join(s['sentence'])}")

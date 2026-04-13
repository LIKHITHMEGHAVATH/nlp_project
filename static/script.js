document.addEventListener('DOMContentLoaded', () => {
    const sentenceInput = document.getElementById('sentenceInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const interactiveArea = document.getElementById('interactiveArea');
    const tokenContainer = document.getElementById('tokenContainer');
    const resultsArea = document.getElementById('resultsArea');
    
    const leskResult = document.getElementById('leskResult');
    const supResult = document.getElementById('supResult');
    const inventoryResult = document.getElementById('inventoryResult');

    let currentTokens = [];

    async function analyzeSentence() {
        const sentence = sentenceInput.value.trim();
        if (!sentence) return;

        analyzeBtn.disabled = true;
        analyzeBtn.innerText = 'Analyzing...';

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sentence })
            });
            
            const data = await response.json();
            currentTokens = data.tokens;
            
            renderTokens(currentTokens);
            interactiveArea.classList.remove('hidden');
            resultsArea.classList.add('hidden');
            
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to analyze sentence. Is the server running?');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.innerText = 'Analyze';
        }
    }

    function renderTokens(tokens) {
        tokenContainer.innerHTML = '';
        tokens.forEach((token, index) => {
            const span = document.createElement('span');
            span.className = 'token';
            span.innerText = token;
            span.onclick = () => selectToken(index, span);
            tokenContainer.appendChild(span);
        });
    }

    async function selectToken(index, element) {
        // Toggle UI
        document.querySelectorAll('.token').forEach(t => t.classList.remove('active'));
        element.classList.add('active');
        
        resultsArea.classList.remove('hidden');
        showLoading();

        try {
            const response = await fetch('/api/disambiguate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    tokens: currentTokens,
                    target_index: index
                })
            });
            
            const data = await response.json();
            renderResults(data);
            
        } catch (error) {
            console.error('Error:', error);
            leskResult.innerHTML = '<p class="error">Error retrieving prediction.</p>';
            supResult.innerHTML = '<p class="error">Error retrieving prediction.</p>';
        }
    }

    function showLoading() {
        const loadingHtml = '<p class="loading">Processing senses...</p>';
        leskResult.innerHTML = loadingHtml;
        supResult.innerHTML = loadingHtml;
        inventoryResult.innerHTML = loadingHtml;
    }

    function renderResults(data) {
        // Render Lesk
        leskResult.innerHTML = renderSense(data.lesk, 'Lesk Overlap');
        
        // Render Supervised
        if (data.has_supervised) {
            supResult.innerHTML = renderSense(data.supervised, 'Model Inference');
        } else {
            supResult.innerHTML = '<p class="hint">Supervised model not loaded. Falling back to default.</p>';
        }

        // Render Inventory
        inventoryResult.innerHTML = '';
        data.candidates.forEach(sense => {
            const item = document.createElement('div');
            item.className = 'inventory-item';
            item.innerHTML = `
                <div class="synset-name">${sense.name}</div>
                <div class="definition">${sense.definition}</div>
            `;
            inventoryResult.appendChild(item);
        });
    }

    function renderSense(sense, method) {
        if (!sense) {
            return `
                <p class="hint">No clear sense identified using ${method}.</p>
                <p class="definition">WordNet could not match this word form in this context.</p>
            `;
        }

        const exampleHtml = sense.examples && sense.examples.length > 0 
            ? `<div class="example">"${sense.examples[0]}"</div>` 
            : '';

        return `
            <div class="synset-name">${sense.name}</div>
            <div class="definition">${sense.definition}</div>
            ${exampleHtml}
        `;
    }

    // Event Listeners
    analyzeBtn.addEventListener('click', analyzeSentence);
    sentenceInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') analyzeSentence();
    });
});

document.addEventListener('DOMContentLoaded', () => {
    const analyzeBtn = document.getElementById('analyze-btn');
    const textInput = document.getElementById('text-input');
    const resultSection = document.getElementById('result-section');
    const emojiContainer = document.getElementById('emoji-container');
    const emotionText = document.getElementById('emotion-text');
    
    const emotionEmojis = {
        'sadness': '😢',
        'anger': '😠',
        'love': '🥰',
        'surprise': '😲',
        'fear': '😨',
        'joy': '😄'
    };

    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) return;

        // UI Loading State
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = `
            <span>Analyzing...</span>
            <svg class="spinner" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="12" y1="2" x2="12" y2="6"></line>
                <line x1="12" y1="18" x2="12" y2="22"></line>
                <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line>
                <line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line>
                <line x1="2" y1="12" x2="6" y2="12"></line>
                <line x1="18" y1="12" x2="22" y2="12"></line>
                <line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line>
                <line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line>
            </svg>
        `;
        
        try {
            // Call the local backend API
            const response = await fetch('http://127.0.0.1:8000/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text: text })
            });
            
            const data = await response.json();
            const emotion = data.sentiment.toLowerCase();
            
            // Update UI
            emojiContainer.innerText = emotionEmojis[emotion] || '🤔';
            emotionText.innerText = emotion;
            
            // Remove previous classes and add the new one for color styling
            emotionText.className = 'emotion-name ' + emotion;
            
            resultSection.classList.remove('hidden');
            setTimeout(() => {
                resultSection.classList.add('visible');
            }, 10);
            
        } catch (error) {
            console.error('Error analyzing text:', error);
            emojiContainer.innerText = '⚠️';
            emotionText.innerText = 'Error connecting to API';
            emotionText.className = 'emotion-name anger';
            
            resultSection.classList.remove('hidden');
            setTimeout(() => {
                resultSection.classList.add('visible');
            }, 10);
        } finally {
            // Reset Button
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `
                <span>Analyze Emotion</span>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <line x1="22" y1="2" x2="11" y2="13"></line>
                    <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                </svg>
            `;
        }
    });
    
    // Add simple CSS animation for the spinner programmatically
    const style = document.createElement('style');
    style.innerHTML = `
        @keyframes spin { 100% { transform: rotate(360deg); } }
        .spinner { animation: spin 1s linear infinite; }
    `;
    document.head.appendChild(style);
});

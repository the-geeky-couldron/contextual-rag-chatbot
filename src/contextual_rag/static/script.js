document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const chatMessages = document.getElementById('chat-messages');
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const btnSend = document.getElementById('btn-send');
    const statMessages = document.getElementById('stat-messages');
    const btnClearChat = document.getElementById('btn-clear-chat');
    
    // Ingest DOM Elements
    const btnIngest = document.getElementById('btn-ingest');
    const ingestPath = document.getElementById('ingest-path');
    const ingestStatus = document.getElementById('ingest-status');
    
    // Citations Elements
    const citationsPanel = document.getElementById('citations-panel');
    const citationsList = document.getElementById('citations-list');
    const citationsPlaceholder = document.getElementById('citations-placeholder');
    const btnCloseCitations = document.getElementById('btn-close-citations');

    // State
    let conversationHistory = [];
    let currentCitations = [];

    // Configure marked for Markdown parsing
    marked.setOptions({
        breaks: true,
        gfm: true
    });

    // --- Input Auto-resize ---
    chatInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';
        btnSend.disabled = this.value.trim() === '';
    });

    chatInput.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if(!btnSend.disabled) {
                chatForm.dispatchEvent(new Event('submit'));
            }
        }
    });

    // --- Chat Flow ---
    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const message = chatInput.value.trim();
        if(!message) return;

        // Reset input
        chatInput.value = '';
        chatInput.style.height = 'auto';
        btnSend.disabled = true;

        // Add User Message
        appendMessage('user', message);
        conversationHistory.push({ role: 'user', content: message });
        updateStats();

        // Show typing indicator
        const typingId = showTypingIndicator();

        try {
            // API Call
            const response = await fetch('/v1/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: message,
                    conversation_history: conversationHistory.slice(0, -1) // Excluding the latest one we just appended since backend handles query separately
                })
            });

            removeTypingIndicator(typingId);

            if (!response.ok) {
                throw new Error(`Server returned ${response.status}`);
            }

            const data = await response.json();
            
            // Add Assistant Message
            appendMessage('assistant', data.answer);
            conversationHistory.push({ role: 'assistant', content: data.answer });
            updateStats();

            // Handle Citations
            if (data.citations && data.citations.length > 0) {
                renderCitations(data.citations);
                citationsPanel.classList.remove('hidden');
            } else {
                renderCitations([]);
            }

        } catch (error) {
            removeTypingIndicator(typingId);
            appendMessage('assistant', `**Error:** Could not connect to the server. ${error.message}`);
        }
    });

    // --- UI Helper Functions ---
    function appendMessage(role, content) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${role}`;
        
        const avatarDiv = document.createElement('div');
        avatarDiv.className = 'avatar';
        avatarDiv.innerHTML = role === 'user' ? '<i class="fa-solid fa-user"></i>' : '<i class="fa-solid fa-robot"></i>';
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        // Parse markdown formatting
        contentDiv.innerHTML = marked.parse(content);
        
        msgDiv.appendChild(avatarDiv);
        msgDiv.appendChild(contentDiv);
        
        chatMessages.appendChild(msgDiv);
        scrollToBottom();
    }

    function showTypingIndicator() {
        const id = 'typing-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message assistant';
        msgDiv.id = id;
        
        msgDiv.innerHTML = `
            <div class="avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="message-content">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        `;
        
        chatMessages.appendChild(msgDiv);
        scrollToBottom();
        return id;
    }

    function removeTypingIndicator(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function updateStats() {
        statMessages.textContent = conversationHistory.length;
    }

    // --- Citations Functions ---
    function renderCitations(citations) {
        currentCitations = citations;
        citationsList.innerHTML = '';
        
        if (citations.length === 0) {
            citationsPlaceholder.classList.remove('hidden');
            return;
        }

        citationsPlaceholder.classList.add('hidden');
        
        citations.forEach((cit, index) => {
            const citEl = document.createElement('div');
            citEl.className = 'citation-item';
            
            // Format score as percentage
            const scorePercent = (cit.score * 100).toFixed(1) + '%';
            
            citEl.innerHTML = `
                <div class="citation-title">
                    <i class="fa-solid fa-file-lines"></i>
                    <span title="${cit.source_path}">${cit.title || 'Unknown Document'}</span>
                </div>
                <div class="citation-meta">
                    <span>${cit.channel} • Chunk ${cit.chunk_index}</span>
                    <span class="score-badge">Relevance: ${scorePercent}</span>
                </div>
            `;
            
            citationsList.appendChild(citEl);
        });
    }

    btnCloseCitations.addEventListener('click', () => {
        citationsPanel.classList.add('hidden');
    });

    // --- Action Handlers ---
    btnClearChat.addEventListener('click', () => {
        if(confirm('Are you sure you want to clear the conversation?')) {
            conversationHistory = [];
            
            // Keep only the welcome message
            const welcomeMsg = chatMessages.firstElementChild;
            chatMessages.innerHTML = '';
            if(welcomeMsg) chatMessages.appendChild(welcomeMsg);
            
            updateStats();
            renderCitations([]);
            citationsPanel.classList.add('hidden');
        }
    });

    btnIngest.addEventListener('click', async () => {
        const path = ingestPath.value.trim();
        if(!path) {
            showStatus('ingest-status', 'Please provide a valid path.', 'error');
            return;
        }

        btnIngest.disabled = true;
        btnIngest.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
        showStatus('ingest-status', 'Ingesting...', '');

        try {
            const response = await fetch('/v1/ingest', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ paths: [path] })
            });

            const data = await response.json();

            if (response.ok) {
                showStatus('ingest-status', `Successfully ingested ${data.ingested_chunks} chunks.`, 'success');
                ingestPath.value = '';
            } else {
                showStatus('ingest-status', data.detail || 'Ingestion failed.', 'error');
            }
        } catch (error) {
            showStatus('ingest-status', 'Network error occurred.', 'error');
        } finally {
            btnIngest.disabled = false;
            btnIngest.innerHTML = '<i class="fa-solid fa-upload"></i>';
        }
    });

    function showStatus(elementId, text, type) {
        const el = document.getElementById(elementId);
        el.textContent = text;
        el.className = 'status-msg';
        if(type === 'error') el.classList.add('status-error');
        if(type === 'success') el.classList.add('status-success');
        
        // Clear status after 5 seconds if it's success/error
        if(type) {
            setTimeout(() => {
                if(el.textContent === text) el.textContent = '';
            }, 5000);
        }
    }
});

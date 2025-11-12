// Global state
const state = {
    currentAudioRecorder: null,
    searchAudioChunks: [],
    questionAudioChunks: [],
    selectedPaperIds: [],
    papers: [],
    selectedPapers: {}
};

const API_BASE = '';

// ============================================================================
// TAB MANAGEMENT
// ============================================================================

function switchTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Remove active from all buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Show selected tab
    document.getElementById(tabName).classList.add('active');
    
    // Activate button
    event.target.classList.add('active');
}

// ============================================================================
// SEARCH PAPERS
// ============================================================================

async function searchPapers() {
    const query = document.getElementById('searchQuery').value.trim();
    if (!query) {
        alert('Please enter a search query');
        return;
    }
    
    showLoading('searchResults');
    
    try {
        const response = await fetch(`${API_BASE}/api/search?query=${encodeURIComponent(query)}`);
        const data = await response.json();
        
        if (data.success) {
            state.papers = data.papers;
            displaySearchResults(data.papers);
            displayPaperSelection(data.papers);
        } else {
            displayError('Search failed: ' + data.detail);
        }
    } catch (error) {
        displayError('Error searching papers: ' + error.message);
    }
}

function displaySearchResults(papers) {
    const container = document.getElementById('searchResults');
    
    if (papers.length === 0) {
        container.innerHTML = '<p>No papers found. Try a different search query.</p>';
        return;
    }
    
    let html = `<h3>Found ${papers.length} papers</h3>`;
    
    papers.forEach(paper => {
        html += `
            <div class="paper-item">
                <h4>${paper.title}</h4>
                <p>${paper.summary.substring(0, 200)}...</p>
                <div class="paper-meta">
                    <span>Authors: ${paper.authors.slice(0, 2).join(', ')}</span>
                    <span>Year: ${paper.year}</span>
                    <span>Published: ${paper.published}</span>
                </div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

function displayPaperSelection(papers) {
    const selectionDiv = document.getElementById('paperSelection');
    const checkboxesDiv = document.getElementById('paperCheckboxes');
    
    let html = '';
    papers.forEach(paper => {
        html += `
            <div class="checkbox-item">
                <input type="checkbox" id="paper-${paper.id}" value="${paper.id}" onchange="updateSelectedPapers()">
                <label for="paper-${paper.id}">${paper.title.substring(0, 100)}...</label>
            </div>
        `;
    });
    
    checkboxesDiv.innerHTML = html;
    selectionDiv.style.display = 'block';
}

function updateSelectedPapers() {
    const checkboxes = document.querySelectorAll('#paperCheckboxes input[type="checkbox"]:checked');
    state.selectedPaperIds = Array.from(checkboxes).map(cb => cb.value);
    
    if (state.selectedPaperIds.length > 3) {
        alert('Maximum 3 papers can be selected');
        event.target.checked = false;
        state.selectedPaperIds = state.selectedPaperIds.filter(id => id !== event.target.value);
        return;
    }
}

async function selectPapers() {
    if (state.selectedPaperIds.length === 0) {
        alert('Please select at least one paper');
        return;
    }
    
    showLoading('selectedPapersInfo');
    
    try {
        const response = await fetch(`${API_BASE}/api/select-papers`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                paper_ids: state.selectedPaperIds
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            state.selectedPapers = data.papers;
            displaySelectedPapersInfo(data.papers);
            updateQATab();
            displaySuccessMessage(`Successfully loaded ${data.selected_count} paper(s)!`);
        } else {
            displayError('Failed to select papers: ' + data.detail);
        }
    } catch (error) {
        displayError('Error selecting papers: ' + error.message);
    }
}

function displaySelectedPapersInfo(papers) {
    const container = document.getElementById('selectedPapersInfo');
    
    let html = '<div class="success"><strong>✓ Papers Selected:</strong><br>';
    papers.forEach(paper => {
        html += `• ${paper.title.substring(0, 80)}...<br>`;
    });
    html += '</div>';
    
    container.innerHTML = html;
    container.parentElement.querySelector('.info-box') && container.parentElement.querySelector('.info-box').classList.add('show');
}

// ============================================================================
// AUDIO RECORDING - SEARCH
// ============================================================================

function recordSearchQuery() {
    document.getElementById('searchAudioRecorder').style.display = 'block';
    startRecordingSearch();
}

async function startRecordingSearch() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        state.currentAudioRecorder = new MediaRecorder(stream);
        state.searchAudioChunks = [];
        
        state.currentAudioRecorder.ondataavailable = (event) => {
            state.searchAudioChunks.push(event.data);
        };
        
        state.currentAudioRecorder.onstart = () => {
            document.getElementById('recordSearchBtn').style.display = 'none';
            document.getElementById('stopSearchBtn').style.display = 'inline-block';
            document.getElementById('searchRecordingStatus').textContent = '🔴 Recording...';
        };
        
        state.currentAudioRecorder.start();
    } catch (error) {
        displayError('Microphone access denied: ' + error.message);
    }
}

function stopRecordingSearch() {
    if (state.currentAudioRecorder) {
        state.currentAudioRecorder.onstop = async () => {
            const audioBlob = new Blob(state.searchAudioChunks, { type: 'audio/webm' });
            const audioUrl = URL.createObjectURL(audioBlob);
            document.getElementById('searchAudioPlayback').src = audioUrl;
            document.getElementById('searchAudioPlayback').style.display = 'block';
            
            document.getElementById('stopSearchBtn').style.display = 'none';
            document.getElementById('recordSearchBtn').style.display = 'inline-block';
            document.getElementById('searchRecordingStatus').textContent = '⏹️ Recording stopped. Transcribing...';
            
            await transcribeSearchAudio(audioBlob);
        };
        
        state.currentAudioRecorder.stop();
    }
}

async function transcribeSearchAudio(audioBlob) {
    try {
        const formData = new FormData();
        formData.append('file', audioBlob, 'search_audio.webm');
        
        const response = await fetch(`${API_BASE}/api/transcribe`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            document.getElementById('searchQuery').value = data.text;
            document.getElementById('searchRecordingStatus').textContent = '✓ Transcribed: ' + data.text;
            await searchPapers();
        } else {
            displayError('Transcription failed');
        }
    } catch (error) {
        displayError('Transcription error: ' + error.message);
    }
}

// ============================================================================
// AUDIO RECORDING - QUESTION
// ============================================================================

function recordQuestion() {
    document.getElementById('questionAudioRecorder').style.display = 'block';
    startRecordingQuestion();
}

async function startRecordingQuestion() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        state.currentAudioRecorder = new MediaRecorder(stream);
        state.questionAudioChunks = [];
        
        state.currentAudioRecorder.ondataavailable = (event) => {
            state.questionAudioChunks.push(event.data);
        };
        
        state.currentAudioRecorder.onstart = () => {
            document.getElementById('recordQBtn').style.display = 'none';
            document.getElementById('stopQBtn').style.display = 'inline-block';
            document.getElementById('questionRecordingStatus').textContent = '🔴 Recording...';
        };
        
        state.currentAudioRecorder.start();
    } catch (error) {
        displayError('Microphone access denied: ' + error.message);
    }
}

function stopRecordingQuestion() {
    if (state.currentAudioRecorder) {
        state.currentAudioRecorder.onstop = async () => {
            const audioBlob = new Blob(state.questionAudioChunks, { type: 'audio/webm' });
            const audioUrl = URL.createObjectURL(audioBlob);
            document.getElementById('questionAudioPlayback').src = audioUrl;
            document.getElementById('questionAudioPlayback').style.display = 'block';
            
            document.getElementById('stopQBtn').style.display = 'none';
            document.getElementById('recordQBtn').style.display = 'inline-block';
            document.getElementById('questionRecordingStatus').textContent = '⏹️ Recording stopped. Transcribing...';
            
            await transcribeQuestionAudio(audioBlob);
        };
        
        state.currentAudioRecorder.stop();
    }
}

async function transcribeQuestionAudio(audioBlob) {
    try {
        const formData = new FormData();
        formData.append('file', audioBlob, 'question_audio.webm');
        
        const response = await fetch(`${API_BASE}/api/transcribe`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            document.getElementById('questionQuery').value = data.text;
            document.getElementById('questionRecordingStatus').textContent = '✓ Transcribed: ' + data.text;
            await askQuestion();
        } else {
            displayError('Transcription failed');
        }
    } catch (error) {
        displayError('Transcription error: ' + error.message);
    }
}

// ============================================================================
// Q&A
// ============================================================================

function updateQATab() {
    const container = document.getElementById('selectedPapersList');
    
    let html = '<div class="papers-list"><strong>Selected papers:</strong><br>';
    state.selectedPapers.forEach(paper => {
        html += `<span class="paper-badge">${paper.title.substring(0, 50)}...</span>`;
    });
    html += '</div>';
    
    container.innerHTML = html;
}

async function askQuestion() {
    const question = document.getElementById('questionQuery').value.trim();
    
    if (!question) {
        alert('Please enter a question');
        return;
    }
    
    if (state.selectedPapers.length === 0) {
        alert('Please select papers first');
        return;
    }
    
    showLoading('qaResults');
    
    try {
        let allResults = '';
        
        for (const paper of state.selectedPapers) {
            const response = await fetch(`${API_BASE}/api/ask-question`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    paper_id: paper.id,
                    question: question
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                allResults += `
                    <div class="answer-box">
                        <h4>📄 ${paper.title.substring(0, 60)}...</h4>
                        <p><strong>Q:</strong> ${data.question}</p>
                        <p><strong>A:</strong> ${data.answer}</p>
                        <div class="sources">
                            <strong>Sources:</strong><br>
                            ${data.sources.map((s, i) => `${i+1}. ${s}`).join('<br>')}
                        </div>
                    </div>
                `;
            }
        }
        
        document.getElementById('qaResults').innerHTML = allResults;
        document.getElementById('questionQuery').value = '';
    } catch (error) {
        displayError('Error getting answer: ' + error.message);
    }
}

// ============================================================================
// COMPARISON
// ============================================================================

async function loadComparison() {
    if (state.selectedPapers.length === 0) {
        alert('Please select papers first');
        return;
    }
    
    showLoading('comparisonResults');
    
    try {
        const response = await fetch(`${API_BASE}/api/compare-papers`, {
            method: 'POST'
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayComparison(data.comparison);
        } else {
            displayError('Comparison failed');
        }
    } catch (error) {
        displayError('Error comparing papers: ' + error.message);
    }
}

function displayComparison(comparison) {
    const container = document.getElementById('comparisonResults');
    
    let html = '<table class="comparison-table"><thead><tr><th>Property</th>';
    const paperIds = Object.keys(comparison);
    paperIds.forEach(id => {
        html += `<th>${comparison[id].title.substring(0, 30)}...</th>`;
    });
    html += '</tr></thead><tbody>';
    
    const properties = ['authors', 'published', 'year', 'categories', 'summary'];
    properties.forEach(prop => {
        html += `<tr><td><strong>${prop.toUpperCase()}</strong></td>`;
        paperIds.forEach(id => {
            html += `<td>${comparison[id][prop] || 'N/A'}</td>`;
        });
        html += '</tr>';
    });
    
    html += '</tbody></table>';
    
    container.innerHTML = html;
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

function showLoading(elementId) {
    document.getElementById(elementId).innerHTML = '<div class="loading"></div> Loading...';
}

function displayError(message) {
    const container = document.getElementById('searchResults') || 
                     document.getElementById('qaResults') || 
                     document.getElementById('comparisonResults');
    if (container) {
        container.innerHTML = `<div class="error">❌ ${message}</div>`;
    }
}

function displaySuccessMessage(message) {
    console.log('✓ ' + message);
}

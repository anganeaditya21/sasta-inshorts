/**
 * NewsPulse AI — Frontend Client Application Logic
 */

const API_BASE = window.location.origin.includes('localhost') || window.location.origin.includes('127.0.0.1')
  ? 'http://127.0.0.1:8000'
  : window.location.origin;

let allArticles = [];
let currentCategory = 'all';
let currentRegion = localStorage.getItem('news_region') || 'global';

// Sample article for quick demonstration
const SAMPLE_ARTICLE = `The United Nations Environment Programme released its comprehensive global climate assessment on Monday, outlining accelerated decarbonisation milestones for international energy grids. Representatives from over seventy signatory nations convened in Geneva to ratify framework guidelines regarding renewable infrastructure investments, industrial methane mitigation, and transparent carbon accounting standards. Technical working groups emphasized that immediate scaling of offshore wind, grid-scale battery storage, and advanced geothermal systems will be vital to maintaining temperature targets. Several sovereign wealth funds pledged additional capital facilities to subsidize clean energy transitions in developing economies.`;

document.addEventListener('DOMContentLoaded', () => {
  initSystem();
  setupEventListeners();
});

async function initSystem() {
  await checkHealth();
  await loadArticles();
}

function setupEventListeners() {
  // Region Slider Toggle
  const regionToggle = document.getElementById('region-toggle');
  const labelGlobal = document.getElementById('label-global');
  const labelIndia = document.getElementById('label-india');

  function updateRegionUI() {
    if (currentRegion === 'india') {
      labelGlobal?.classList.remove('active');
      labelIndia?.classList.add('active');
    } else {
      labelIndia?.classList.remove('active');
      labelGlobal?.classList.add('active');
    }
  }

  if (regionToggle) {
    regionToggle.checked = (currentRegion === 'india');
    updateRegionUI();

    regionToggle.addEventListener('change', async () => {
      currentRegion = regionToggle.checked ? 'india' : 'global';
      localStorage.setItem('news_region', currentRegion);
      updateRegionUI();
      showToast(`Switched to ${currentRegion === 'india' ? '🇮🇳 Indian' : '🌍 Global'} news feed.`, 'info');
      await checkHealth();
      await loadArticles();
      if (allArticles.length === 0) {
        await triggerRefresh();
      }
    });
  }

  // Category filter pills
  document.querySelectorAll('.pill').forEach(btn => {
    btn.addEventListener('click', (e) => {
      document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      currentCategory = btn.dataset.category;
      filterAndRenderArticles();
    });
  });

  // Search input
  const searchInput = document.getElementById('search-input');
  searchInput.addEventListener('input', () => {
    filterAndRenderArticles();
  });

  // Refresh button
  const btnRefresh = document.getElementById('btn-refresh');
  btnRefresh.addEventListener('click', async () => {
    await triggerRefresh();
  });

  // Interactive Summarizer Form
  const customTextArea = document.getElementById('custom-text');
  const wordCountDisplay = document.getElementById('input-word-count');
  const slider = document.getElementById('target-length-slider');
  const sliderVal = document.getElementById('target-length-display');

  customTextArea.addEventListener('input', () => {
    const text = customTextArea.value.trim();
    const words = text ? text.split(/\s+/).length : 0;
    wordCountDisplay.textContent = `${words} words | ${text.length} chars`;
  });

  slider.addEventListener('input', () => {
    sliderVal.textContent = `${slider.value} words`;
  });

  document.getElementById('btn-sample-article').addEventListener('click', () => {
    customTextArea.value = SAMPLE_ARTICLE;
    customTextArea.dispatchEvent(new Event('input'));
  });

  document.getElementById('summarize-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    await handleCustomSummarize();
  });

  // Copy summary
  document.getElementById('btn-copy-summary').addEventListener('click', () => {
    const summaryText = document.getElementById('result-text').textContent;
    navigator.clipboard.writeText(summaryText).then(() => {
      showToast('Executive summary copied to clipboard!', 'success');
    });
  });

  // Modal close
  document.getElementById('modal-close').addEventListener('click', closeModal);
  document.getElementById('article-modal').addEventListener('click', (e) => {
    if (e.target.id === 'article-modal') closeModal();
  });
}

async function triggerRefresh() {
  const btnRefresh = document.getElementById('btn-refresh');
  btnRefresh?.classList.add('loading');
  showToast(`Refreshing ${currentRegion === 'india' ? '🇮🇳 Indian' : '🌍 Global'} live news feeds...`, 'info');
  try {
    const resp = await fetch(`${API_BASE}/news/refresh?region=${currentRegion}`, { method: 'POST' });
    const data = await resp.json();
    showToast(`Updated! ${data.new_articles_added || 0} new stories added.`, 'success');
    await checkHealth();
    await loadArticles();
  } catch (err) {
    showToast('Could not refresh live feeds.', 'error');
  } finally {
    btnRefresh?.classList.remove('loading');
  }
}

async function checkHealth() {
  const statusIndicator = document.getElementById('system-status');
  const statusText = document.getElementById('status-text');
  const statArticles = document.getElementById('stat-articles');

  try {
    const resp = await fetch(`${API_BASE}/health`);
    if (resp.ok) {
      const data = await resp.json();
      statusIndicator.classList.add('online');
      const regionCount = currentRegion === 'india' ? (data.indian_articles ?? 0) : (data.global_articles ?? 0);
      statusText.textContent = `Online • ${regionCount} Cached`;
      if (statArticles) statArticles.textContent = `${data.articles_in_db}`;
    } else {
      throw new Error('API not healthy');
    }
  } catch (err) {
    statusIndicator.classList.remove('online');
    statusText.textContent = 'Backend Offline';
  }
}

async function loadArticles() {
  const grid = document.getElementById('articles-grid');
  grid.innerHTML = `
    <div class="loading-state">
      <div class="spinner"></div>
      <p>Loading real-time executive summaries...</p>
    </div>`;

  try {
    const regionQuery = currentRegion ? `&region=${currentRegion}` : '';
    const resp = await fetch(`${API_BASE}/news?limit=100${regionQuery}`);
    if (!resp.ok) throw new Error('Failed to load articles');
    allArticles = await resp.json();
    filterAndRenderArticles();
  } catch (err) {
    grid.innerHTML = `
      <div class="loading-state">
        <p style="color: #f87171;">Unable to connect to FastAPI backend at ${API_BASE}. Ensure server is running.</p>
      </div>`;
  }
}

function filterAndRenderArticles() {
  const grid = document.getElementById('articles-grid');
  const searchTerm = document.getElementById('search-input').value.toLowerCase().trim();

  let filtered = allArticles;

  if (currentCategory !== 'all') {
    filtered = filtered.filter(a => a.category && a.category.toLowerCase() === currentCategory.toLowerCase());
  }

  if (searchTerm) {
    filtered = filtered.filter(a => 
      a.title.toLowerCase().includes(searchTerm) || 
      a.summary.toLowerCase().includes(searchTerm) ||
      a.article_text.toLowerCase().includes(searchTerm)
    );
  }

  if (filtered.length === 0) {
    grid.innerHTML = `
      <div class="loading-state">
        <p style="color: var(--text-dim);">No articles found matching your criteria.</p>
      </div>`;
    return;
  }

  grid.innerHTML = filtered.map(a => renderArticleCard(a)).join('');

  // Attach card event listeners
  document.querySelectorAll('.btn-read-context').forEach(btn => {
    btn.addEventListener('click', () => {
      const articleId = btn.dataset.id;
      const article = allArticles.find(item => item.id === articleId);
      if (article) openModal(article);
    });
  });

  document.querySelectorAll('.btn-copy-card').forEach(btn => {
    btn.addEventListener('click', () => {
      const summary = btn.dataset.summary;
      navigator.clipboard.writeText(summary).then(() => {
        showToast('Summary copied!', 'success');
      });
    });
  });
}

function renderArticleCard(article) {
  const catClass = `cat-${article.category.toLowerCase().replace(/[^a-z0-9]/g, '-')}`;
  const words = article.summary ? article.summary.split(/\s+/).length : article.word_count;
  const dateStr = article.pub_date && article.pub_date !== 'Live' 
    ? `<span class="date-tag" style="font-size: 0.72rem; color: var(--text-dim); margin-left: auto;">${escapeHtml(article.pub_date.substring(0, 22))}</span>`
    : `<span class="date-tag" style="font-size: 0.72rem; color: var(--accent-green); margin-left: auto;">● Breaking</span>`;

  return `
    <article class="article-card" id="card-${article.id}">
      <div>
        <div class="card-top" style="display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;">
          <span class="category-tag ${catClass}">${article.category}</span>
          <span class="source-tag">${article.source || 'News Feed'}</span>
          ${dateStr}
        </div>
        <h3 class="card-title" style="margin-top: 0.75rem;">${escapeHtml(article.title)}</h3>
      </div>

      <div class="summary-container">
        <div class="summary-label">
          <span>AI Abstractive Summary</span>
          <span>${words} words</span>
        </div>
        <p class="summary-text">${escapeHtml(article.summary)}</p>
      </div>

      <div class="card-footer">
        <button class="btn btn-outline btn-sm btn-read-context" data-id="${article.id}">
          Read Context
        </button>
        <button class="btn btn-outline btn-sm btn-copy-card" data-summary="${escapeHtml(article.summary)}" title="Copy Summary">
          Copy
        </button>
      </div>
    </article>
  `;
}

async function handleCustomSummarize() {
  const text = document.getElementById('custom-text').value.trim();
  const targetLength = parseInt(document.getElementById('target-length-slider').value, 10);
  const submitBtn = document.getElementById('btn-submit-summarize');
  const btnText = document.getElementById('btn-text');
  const spinner = document.getElementById('summarize-spinner');
  const resultBox = document.getElementById('summary-result-box');

  if (text.split(/\s+/).length < 20) {
    showToast('Please provide at least 20 words for summarization.', 'warning');
    return;
  }

  submitBtn.disabled = true;
  btnText.textContent = 'Generating...';
  spinner.classList.remove('hidden');

  try {
    const startTime = performance.now();
    const resp = await fetch(`${API_BASE}/summarize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text, target_length: targetLength })
    });

    if (!resp.ok) throw new Error('Summarization failed');
    const data = await resp.json();

    const inputWords = text.split(/\s+/).length;
    const summaryWords = data.word_count;
    const compression = Math.round((1 - (summaryWords / inputWords)) * 100);

    // Populate result elements
    document.getElementById('result-text').textContent = data.summary;
    document.getElementById('res-cached-tag').textContent = data.cached ? '⚡ Cached (<5ms)' : '✨ Generated (Fresh)';
    document.getElementById('res-model-tag').textContent = data.model_used;
    document.getElementById('res-words-tag').textContent = `${summaryWords} words`;
    document.getElementById('res-latency-tag').textContent = `${data.latency_ms} ms`;
    document.getElementById('res-compression').textContent = `Compression: -${compression}%`;

    resultBox.classList.remove('hidden');
    resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    showToast(data.cached ? 'Loaded from SQLite cache!' : 'Generated fresh summary!', 'success');
  } catch (err) {
    showToast('Summarization error: ' + err.message, 'error');
  } finally {
    submitBtn.disabled = false;
    btnText.textContent = 'Generate AI Summary';
    spinner.classList.add('hidden');
  }
}

function openModal(article) {
  const modal = document.getElementById('article-modal');
  document.getElementById('modal-category').textContent = article.category;
  document.getElementById('modal-title').textContent = article.title;
  document.getElementById('modal-meta').textContent = `${article.source} • ${article.pub_date || 'Live'}`;
  document.getElementById('modal-summary').textContent = article.summary;
  document.getElementById('modal-text').textContent = article.article_text;
  
  const linkBtn = document.getElementById('modal-link');
  if (article.link) {
    linkBtn.href = article.link;
    linkBtn.classList.remove('hidden');
  } else {
    linkBtn.classList.add('hidden');
  }

  modal.classList.remove('hidden');
}

function closeModal() {
  document.getElementById('article-modal').classList.add('hidden');
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(10px)';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

function escapeHtml(str) {
  if (!str) return '';
  return str.replace(/[&<>'"]/g, 
    tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
  );
}

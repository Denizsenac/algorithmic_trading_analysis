const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const load = () => { try { return JSON.parse(localStorage.getItem('quantai-assets') || '[]'); } catch { return []; } };
let assets = load().map(asset => ({ ...asset, market: asset.market || (asset.symbol.endsWith('.IS') ? 'BIST' : 'US'), currency: asset.currency || (asset.symbol.endsWith('.IS') ? 'TRY' : 'USD'), positionMode: asset.positionMode || (Number(asset.invested) > 0 ? 'manual' : 'shares') })), quotes = {}, editing = null, detailTicker = null, seenNews = JSON.parse(localStorage.getItem('quantai-seen-news') || '{}'), pollBusy = false;
const save = () => localStorage.setItem('quantai-assets', JSON.stringify(assets));
const money = (value, currency = 'USD') => new Intl.NumberFormat('en-US', { style: 'currency', currency, maximumFractionDigits: 2 }).format(Number(value) || 0);
const pnlValue = asset => (asset.pnlDirection === 'loss' ? -1 : 1) * (asset.pnlMode === 'percent' ? (Number(asset.invested || 0) * Number(asset.pnlInput || 0) / 100) : Number(asset.pnlInput || 0));
function position(asset) {
  if (Array.isArray(asset.entries) && asset.entries.length) {
    const additions = asset.entries.filter(entry => entry.type === 'addition');
    const cost = additions.reduce((sum, entry) => sum + Number(entry.amount || 0), 0);
    const recordedPnl = asset.entries.reduce((sum, entry) => sum + (entry.type === 'profit' ? 1 : entry.type === 'loss' ? -1 : 0) * Number(entry.amount || 0), 0);
    const quote = quotes[asset.symbol];
    const marketPnl = quote ? additions.reduce((sum, entry) => { const price = Number(entry.price) || Number(asset.addedPrice) || Number(quote.price); return price > 0 ? sum + Number(entry.amount || 0) * (quote.price / price - 1) : sum; }, 0) : 0;
    const pnl = recordedPnl + marketPnl;
    return { cost, pnl, recordedPnl, marketPnl, value: cost + pnl, percent: cost ? pnl / cost * 100 : 0 };
  }
  const q = quotes[asset.symbol];
  if (asset.positionMode === 'manual' && Number(asset.invested) > 0) {
    const cost = Number(asset.invested), pnl = pnlValue(asset);
    return { cost, pnl, value: cost + pnl, percent: cost ? pnl / cost * 100 : 0 };
  }
  if (Number(asset.shares) > 0) {
    const cost = Number(asset.shares) * Number(asset.cost || 0), value = Number(asset.shares) * Number(q?.price || asset.cost || 0), pnl = value - cost;
    return { cost, pnl, value, percent: cost ? pnl / cost * 100 : 0 };
  }
  return null;
}
function toast(message) { const el = $('#toast'); el.textContent = message; el.classList.add('show'); setTimeout(() => el.classList.remove('show'), 2500); }
function page(name) { $$('.page').forEach(el => el.classList.toggle('active', el.id === name)); $$('.nav-item').forEach(el => el.classList.toggle('active', el.dataset.page === name)); window.scrollTo({ top: 0, behavior: 'smooth' }); if (name === 'alerts') renderAlerts(); }
$$('.nav-item').forEach(button => button.onclick = () => page(button.dataset.page));
function render() {
  const list = $('#assets'); list.innerHTML = ''; $('#emptyState').style.display = assets.length ? 'none' : 'block';
  $('#watchCount').textContent = `${assets.length} asset${assets.length === 1 ? '' : 's'}`;
  assets.forEach(asset => {
    const quote = quotes[asset.symbol], change = quote?.change_pct ?? 0, card = document.createElement('article');
    card.className = 'asset-card';
    const sinceAdded = quote && Number(asset.addedPrice) > 0 ? quote.price - asset.addedPrice : null, sincePct = sinceAdded !== null ? sinceAdded / asset.addedPrice * 100 : null;
    const recorded = position(asset);
    card.innerHTML = `<div class="asset-top"><div class="ticker-icon">${esc(asset.symbol.replace('.IS', '').slice(0, 2))}</div><div><div class="asset-symbol">${esc(asset.symbol)}</div><div class="asset-name">${asset.market === 'BIST' ? 'Borsa Istanbul' : 'United States'} · ${recorded ? `Invested ${money(recorded.cost, asset.currency)}` : 'Watchlist only'}</div></div></div><div class="quote"><strong>${quote ? money(quote.price, asset.currency) : '—'}</strong><small class="${change >= 0 ? 'positive' : 'negative'}">${quote ? `${change >= 0 ? '+' : ''}${change.toFixed(2)}% today` : 'Loading quote'}</small><small class="since-added ${sinceAdded >= 0 ? 'positive' : 'negative'}">${sinceAdded === null ? 'Since added: starting now' : `Since added: ${sinceAdded >= 0 ? '+' : ''}${money(sinceAdded, asset.currency)} (${sincePct >= 0 ? '+' : ''}${sincePct.toFixed(2)}%)`}</small>${recorded ? `<small class="overall-line ${recorded.pnl >= 0 ? 'positive' : 'negative'}">Overall change ${recorded.pnl >= 0 ? '+' : ''}${money(recorded.pnl, asset.currency)}</small>` : ''}<button class="details-button">Details ↗</button></div>`;
    card.onclick = () => openAssetDetails(asset.symbol); card.querySelector('.details-button').onclick = event => { event.stopPropagation(); openAssetDetails(asset.symbol); }; list.append(card);
  });
  const positions = assets.map(asset => ({ asset, detail: position(asset) })).filter(item => item.detail);
  const currencies = [...new Set(positions.map(item => item.asset.currency))];
  const valueText = currencies.length ? currencies.map(currency => money(positions.filter(item => item.asset.currency === currency).reduce((sum, item) => sum + item.detail.value, 0), currency)).join(' · ') : money(0, 'USD');
  const pnlText = currencies.map(currency => { const amount = positions.filter(item => item.asset.currency === currency).reduce((sum, item) => sum + item.detail.pnl, 0); return `${amount >= 0 ? '+' : ''}${money(amount, currency)}`; }).join(' · ');
  $('#portfolioValue').textContent = valueText;
  $('#portfolioPnl').textContent = positions.length ? `Overall change ${pnlText}` : 'Add holdings to get started';
  $('#portfolioPnl').className = positions.length && positions.every(item => item.detail.pnl >= 0) ? 'positive' : positions.some(item => item.detail.pnl < 0) ? 'negative' : 'muted';
  const budget = JSON.parse(localStorage.getItem('quantai-budget') || 'null');
  if (budget?.amount) {
    $('#budgetCard').classList.remove('hidden');
    const used = positions.filter(item => item.asset.currency === budget.currency).reduce((sum, item) => sum + item.detail.cost, 0), percent = used / budget.amount * 100;
    $('#budgetCaption').textContent = `${money(used, budget.currency)} invested cost basis`;
    $('#budgetProgress').textContent = `${Math.round(percent)}%`; $('#budgetBar').style.width = `${Math.min(percent, 100)}%`;
  } else $('#budgetCard').classList.add('hidden');
  renderPortfolio(); renderAlerts();
}
function renderPortfolio() {
  const el = $('#portfolioList'), positions = assets.map(asset => ({ asset, detail: position(asset) })).filter(item => item.detail);
  const currencies = [...new Set(positions.map(item => item.asset.currency))];
  const totals = currencies.map(currency => { const amount = positions.filter(item => item.asset.currency === currency).reduce((sum, item) => sum + item.detail.pnl, 0); return `${amount >= 0 ? '+' : ''}${money(amount, currency)}`; }).join(' · ');
  $('#portfolioOverall').innerHTML = `<span>OVERALL CHANGE</span><strong class="${positions.every(item => item.detail.pnl >= 0) ? 'positive' : 'negative'}">${positions.length ? totals : money(0, 'USD')}</strong><small>Recorded profit/loss plus market change on invested amounts</small>`;
  el.innerHTML = positions.length ? '' : '<div class="empty"><h3>No positions added</h3><p>Open a watchlist asset and record a new addition, profit or loss.</p><button class="primary-button" onclick="page(\'home\')">Go to my assets</button></div>';
  positions.forEach(({ asset, detail }) => {
    const sign = detail.pnl >= 0 ? '+' : '', card = document.createElement('article'); card.className = 'asset-card'; card.onclick = () => openAssetDetails(asset.symbol);
    card.innerHTML = `<div class="asset-top"><div class="ticker-icon">${esc(asset.symbol.replace('.IS', '').slice(0, 2))}</div><div><div class="asset-symbol">${esc(asset.symbol)} <span class="market-tag">${asset.market === 'BIST' ? 'BIST' : 'US'}</span></div><div class="asset-name">Invested ${money(detail.cost, asset.currency)} · ${detail.percent >= 0 ? '+' : ''}${detail.percent.toFixed(2)}%</div></div></div><div class="quote"><strong>${money(detail.value, asset.currency)}</strong><small class="${detail.pnl >= 0 ? 'positive' : 'negative'}">${sign}${money(detail.pnl, asset.currency)} P&amp;L</small></div>`;
    el.append(card);
  });
}
function renderAlerts() {
  const el = $('#alertsList'), items = assets.filter(asset => asset.alert || asset.lastNotice);
  el.innerHTML = items.length ? '' : '<div class="empty"><h3>No active alerts</h3><p>Tap an asset and enter a target price to create an alert.</p><button class="primary-button" onclick="page(\'home\')">Choose an asset</button></div>';
  items.forEach(asset => { const quote = quotes[asset.symbol], card = document.createElement('article'); card.className = 'asset-card'; card.onclick = () => openEdit(asset.symbol); card.innerHTML = `<div class="asset-top"><div class="ticker-icon">◉</div><div><div class="asset-symbol">${esc(asset.symbol)}</div><div class="asset-name">${asset.alert ? `Price target ${money(asset.alert, asset.currency)}` : esc(asset.lastNotice)}</div></div></div><div class="quote"><strong>${quote ? money(quote.price, asset.currency) : '—'}</strong><small class="muted">Tap to edit</small></div>`; el.append(card); });
}
async function getQuote(symbol) { try { const response = await fetch(`/api/quote/${encodeURIComponent(symbol)}`); if (!response.ok) throw Error(); quotes[symbol] = await response.json(); return quotes[symbol]; } catch { quotes[symbol] = null; } }
async function refresh() {
  if (pollBusy) return; pollBusy = true;
  await Promise.all(assets.map(async asset => {
    const old = quotes[asset.symbol], quote = await getQuote(asset.symbol); if (!quote) return;
    if (!(Number(asset.addedPrice) > 0)) { asset.addedPrice = quote.price; asset.addedAt = new Date().toISOString(); save(); }
    if (asset.alert && ((old?.price < asset.alert && quote.price >= asset.alert) || (old?.price > asset.alert && quote.price <= asset.alert))) { notify(`${asset.symbol} reached ${money(asset.alert, asset.currency)}`); asset.lastNotice = 'Price alert triggered'; asset.alert = 0; save(); }
    if (old && asset.shares) { const delta = (quote.price / old.price - 1) * 100; if (Math.abs(delta) >= 3 && Date.now() - (asset.lastMoveAt || 0) > 3600000) { notify(`${asset.symbol} moved ${delta > 0 ? '+' : ''}${delta.toFixed(2)}%`); asset.lastMoveAt = Date.now(); save(); } }
  })); render(); pollBusy = false;
}
async function fetchNews(symbol, target) {
  try {
    const response = await fetch(`/api/news/${encodeURIComponent(symbol)}`); if (!response.ok) return; const data = await response.json();
    if (target === '#marketNews') { $(target).innerHTML = data.items.length ? data.items.slice(0, 5).map(newsHtml).join('') : '<div class="muted">No recent market headlines found.</div>'; return; }
    const prior = seenNews[symbol] || [], fresh = data.items.filter(item => item.title && !prior.includes(item.title));
    if (fresh.length && prior.length) { notify(`New ${symbol} headline: ${fresh[0].title}`); const asset = assets.find(item => item.symbol === symbol); if (asset) asset.lastNotice = 'New headline'; }
    seenNews[symbol] = data.items.map(item => item.title).filter(Boolean).slice(0, 20); localStorage.setItem('quantai-seen-news', JSON.stringify(seenNews)); save();
  } catch { }
}
function newsHtml(item) { return `<article class="news-card"><a href="${safeUrl(item.url)}" target="_blank" rel="noopener">${esc(item.title || 'Market headline')}</a><small>${esc(item.publisher || 'Market news')} · ${esc((item.date || '').slice(0, 10))}</small></article>`; }
function esc(value) { return String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]); }
function safeUrl(value) { try { const url = new URL(value); return ['http:', 'https:'].includes(url.protocol) ? url.href : '#'; } catch { return '#'; } }
function historyChart(history) {
  const values = history.map(row => Number(row.Close)).filter(Number.isFinite); if (values.length < 2) return '';
  const low = Math.min(...values), range = Math.max(...values) - low || 1;
  const points = values.map((value, index) => `${(index / (values.length - 1) * 580 + 10).toFixed(1)},${(160 - (value - low) / range * 140).toFixed(1)}`).join(' ');
  return `<div class="research-chart"><svg viewBox="0 0 600 180" role="img" aria-label="${values.length}-session closing price chart"><polyline points="${points}" fill="none" stroke="#52e0ad" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg><div><span>${esc(history[0].date)}</span><span>${esc(history.at(-1).date)}</span></div></div>`;
}
async function openAssetDetails(symbol) {
  detailTicker = symbol; page('assetDetail'); $('#assetDetailContent').innerHTML = '<div class="empty"><h3>Loading asset details…</h3></div>';
  const asset = assets.find(item => item.symbol === symbol); if (!asset) return;
  const quote = await getQuote(symbol);
  if (quote && !(Number(asset.addedPrice) > 0)) { asset.addedPrice = quote.price; asset.addedAt = new Date().toISOString(); save(); }
  let history = [];
  try { const response = await fetch(`/api/history/${encodeURIComponent(symbol)}?start=${encodeURIComponent((asset.addedAt || new Date().toISOString()).slice(0, 10))}`); if (response.ok) history = (await response.json()).history || []; } catch { }
  const current = position(asset), delta = quote && Number(asset.addedPrice) > 0 ? quote.price - asset.addedPrice : 0, deltaPct = Number(asset.addedPrice) > 0 ? delta / asset.addedPrice * 100 : 0;
  const entries = (asset.entries || []).slice().reverse();
  $('#assetDetailContent').innerHTML = `<div class="research-header"><div><span class="eyebrow">${asset.market === 'BIST' ? 'BORSA ISTANBUL' : 'UNITED STATES'} · ${esc(asset.addedAt ? asset.addedAt.slice(0, 10) : 'TRACKING')}</span><h2>${esc(symbol)}</h2></div><strong>${quote ? money(quote.price, asset.currency) : '—'}</strong></div><article class="overall-card detail-overall"><span>OVERALL CHANGE</span><strong class="${(current?.pnl || 0) >= 0 ? 'positive' : 'negative'}">${current ? `${current.pnl >= 0 ? '+' : ''}${money(current.pnl, asset.currency)}` : money(0, asset.currency)}</strong><small>Recorded profit/loss plus market change on invested amounts</small></article><div class="research-kpis"><article><span>Price change since added</span><b class="${delta >= 0 ? 'positive' : 'negative'}">${quote ? `${delta >= 0 ? '+' : ''}${money(delta, asset.currency)} · ${deltaPct >= 0 ? '+' : ''}${deltaPct.toFixed(2)}%` : 'Price unavailable'}</b></article><article><span>Market change on investments</span><b class="${(current?.marketPnl || 0) >= 0 ? 'positive' : 'negative'}">${current ? `${current.marketPnl >= 0 ? '+' : ''}${money(current.marketPnl, asset.currency)}` : money(0, asset.currency)}</b></article></div><article class="research-card"><h3>Price since added</h3>${history.length ? historyChart(history) : '<p>Price history could not be loaded for this date range.</p>'}<p class="muted">This chart shows the ticker price. Recorded additions, profits and losses are listed separately below.</p></article><article class="research-card"><div class="detail-actions"><h3>Position entries</h3><button class="text-button" id="editDetailAsset">＋ Add entry</button></div><div class="trade-list">${entries.length ? entries.map(entry => `<div><span>${esc(entry.date ? entry.date.slice(0, 10) : '')} · ${entry.type === 'addition' ? 'New addition' : entry.type === 'profit' ? 'Profit' : 'Loss'}</span><b class="${entry.type === 'loss' ? 'negative' : 'positive'}">${entry.type === 'loss' ? '−' : '+'}${money(entry.amount, asset.currency)}</b></div>`).join('') : '<small class="muted">No amounts recorded yet.</small>'}</div>${current ? `<p class="detail-total">Invested ${money(current.cost, asset.currency)} · Current value ${money(current.value, asset.currency)}</p>` : ''}</article>`;
  $('#editDetailAsset').onclick = () => openEdit(symbol);
}
$('#detailBack').onclick = () => page('home');
function renderResearch(data) {
  const currency = data.currency, bt = data.backtest || {}, prediction = data.prediction || {}, validation = prediction.validation || {};
  const importance = Object.entries(prediction.feature_importance || {}).sort((a, b) => Math.abs(Number(b[1])) - Math.abs(Number(a[1]))).slice(0, 8);
  const indicators = Object.entries(data.indicators || {}).map(([name, value]) => `<div class="indicator"><span>${esc(name.replaceAll('_', ' '))}</span><b>${value == null ? '—' : Number(value).toFixed(2)}</b></div>`).join('');
  const trades = (data.trades || []).filter(trade => trade.Type === 'SELL').slice(-12).reverse();
  const headlines = (data.news || []).map(item => `<article class="news-card"><a href="${safeUrl(item.url)}" target="_blank" rel="noopener">${esc(item.title || 'Market headline')}</a><small>${esc(item.publisher || 'Market news')} · ${esc(item.date.slice(0, 10))} · Sentiment ${Number(item.sentiment || 0).toFixed(2)}</small></article>`).join('');
  $('#researchResult').innerHTML = `<div class="research-header"><div><span class="eyebrow">${esc(data.period.toUpperCase())} ANALYSIS · ${esc(data.updated_at)}</span><h2>${esc(data.symbol)}</h2></div><strong>${money(data.price, currency)}</strong></div><div class="research-kpis"><article><span>Daily move</span><b class="${data.daily_change_pct >= 0 ? 'positive' : 'negative'}">${data.daily_change_pct >= 0 ? '+' : ''}${data.daily_change_pct.toFixed(2)}%</b></article><article><span>AI forecast · ${esc(prediction.date || '')}</span><b>${money(prediction.price, currency)} <small class="${prediction.change_pct >= 0 ? 'positive' : 'negative'}">${prediction.change_pct >= 0 ? '+' : ''}${Number(prediction.change_pct || 0).toFixed(2)}%</small></b></article><article><span>Strategy return</span><b class="${Number(bt.Strategy_ROI) >= 0 ? 'positive' : 'negative'}">${Number(bt.Strategy_ROI || 0).toFixed(2)}%</b></article><article><span>Win rate · ${bt.Closed_Trades || 0} closed</span><b>${Number(bt.Win_Rate || 0).toFixed(1)}%</b></article></div><article class="research-card"><h3>Price history</h3>${historyChart(data.history || [])}</article><article class="research-card"><h3>Latest signal <span class="signal-pill">${esc(data.decision?.action || 'HOLD')}</span></h3><p>${esc(data.decision?.reason || '')}</p><small>Model: ${esc(prediction.model || 'Unavailable')} · Forecast validation: ${validation.samples || 0} samples</small></article><article class="research-card"><h3>Technical indicators</h3><div class="indicator-grid">${indicators || '<span class="muted">No indicators</span>'}</div></article><article class="research-card"><h3>Backtest &amp; risk</h3><div class="research-kpis"><article><span>Final portfolio</span><b>${money(bt.Final_Portfolio || 0, currency)}</b></article><article><span>Buy &amp; hold</span><b>${Number(bt.Benchmark_ROI || 0).toFixed(2)}%</b></article><article><span>Max drawdown</span><b class="negative">${Number(bt.Max_Drawdown || 0).toFixed(2)}%</b></article><article><span>Closed trades</span><b>${bt.Closed_Trades || 0}</b></article></div><div class="trade-list">${trades.length ? trades.map(trade => `<div><span>${esc(trade.Date)} · ${esc(trade.Reason || 'SELL')}</span><b class="${Number(trade.PnL) >= 0 ? 'positive' : 'negative'}">${money(trade.PnL, currency)}</b></div>`).join('') : '<small class="muted">No closed trades in this period.</small>'}</div></article><article class="research-card"><h3>Model feature weights</h3>${importance.length ? `<div class="trade-list">${importance.map(([name, value]) => `<div><span>${esc(name)}</span><b>${Number(value).toFixed(4)}</b></div>`).join('')}</div>` : '<small class="muted">No feature weights returned for this forecast.</small>'}</article><div class="section-heading"><div><span class="eyebrow">TICKER NEWS</span><h2>Headlines</h2></div></div><div class="news-list">${headlines || '<div class="empty compact"><p>No recent ticker headlines were found.</p></div>'}</div><p class="disclaimer">Analysis is informational, not investment advice. Historical backtests and model forecasts do not guarantee future results.</p>`;
}
async function runResearch(query) {
  const target = query.trim(); if (!target) return;
  page('research'); $('#researchQuery').value = target;
  $('#researchResult').innerHTML = '<div class="empty"><h3>Researching market data…</h3><p>Quotes, headlines, indicators, forecast and backtest are loading.</p></div>';
  try {
    const searchResponse = await fetch(`/api/search?q=${encodeURIComponent(target)}`);
    if (!searchResponse.ok) throw Error(searchResponse.status === 404 ? 'No matching ticker found. Try a symbol such as AAPL or THYAO.' : 'Ticker search is temporarily unavailable.');
    const match = await searchResponse.json(), period = $('#researchPeriod').value;
    const response = await fetch(`/api/research/${encodeURIComponent(match.symbol)}?period=${encodeURIComponent(period)}`);
    if (!response.ok) { const body = await response.json().catch(() => ({})); throw Error(body.detail || 'Research data is temporarily unavailable.'); }
    renderResearch(await response.json());
  } catch (error) { $('#researchResult').innerHTML = `<div class="empty"><h3>Research could not be loaded</h3><p>${esc(error.message || 'Check your connection and try again.')}</p></div>`; }
}
$('#researchForm').onsubmit = event => { event.preventDefault(); runResearch($('#researchQuery').value); };
$('#quickResearchForm').onsubmit = event => { event.preventDefault(); $('#researchQuery').value = $('#quickResearch').value; runResearch($('#quickResearch').value); };
function notify(message) { toast(message); if ('Notification' in window && Notification.permission === 'granted') new Notification('QuantAI Pocket', { body: message, icon: '/assets/icon.svg' }); }
async function enableNotify() { if (!('Notification' in window)) { toast('Notifications are not supported by this browser'); return; } const permission = await Notification.requestPermission(); toast(permission === 'granted' ? 'Notifications enabled' : 'Notification permission not granted'); }
$('#notifyBtn').onclick = enableNotify; $('#settingsNotify').onclick = enableNotify; $('#refreshNews').onclick = () => fetchNews('SPY', '#marketNews');
function setMarketDefaults() { $('#assetCurrency').value = $('#marketInput').value === 'BIST' ? 'TRY' : 'USD'; }
$('#marketInput').onchange = setMarketDefaults;
function clearPositionInputs() { $('#entryType').value = 'addition'; $('#entryAmount').value = ''; updateEntryCurrency(); $('#positionSummary').textContent = 'New additions increase invested amount. Profit and loss entries update your total performance.'; }
function updateEntryCurrency() { $('#entryCurrency').textContent = $('#assetCurrency').value; $('#entryAmount').placeholder = `Enter amount in ${$('#assetCurrency').value}`; }
$('#assetCurrency').onchange = updateEntryCurrency;
function openAdd() {
  editing = null; $('#dialogTitle').textContent = 'Add an asset'; $('#symbolInput').value = ''; $('#marketInput').value = 'US'; setMarketDefaults(); clearPositionInputs(); $('#alertInput').value = ''; $('#removeAsset').classList.add('hidden'); $('#assetDialog').showModal();
}
function openEdit(symbol) {
  const asset = assets.find(item => item.symbol === symbol); if (!asset) return;
  editing = symbol; $('#dialogTitle').textContent = symbol; $('#symbolInput').value = asset.symbol; $('#marketInput').value = asset.market || (asset.symbol.endsWith('.IS') ? 'BIST' : 'US'); $('#assetCurrency').value = asset.currency || (asset.market === 'BIST' ? 'TRY' : 'USD');
  clearPositionInputs(); const current = position(asset); $('#positionSummary').textContent = current ? `Current position: ${money(current.cost, asset.currency)} added · ${current.pnl >= 0 ? '+' : ''}${money(current.pnl, asset.currency)} profit/loss` : 'No position amount recorded yet.'; $('#alertInput').value = asset.alert || ''; $('#removeAsset').classList.remove('hidden'); $('#assetDialog').showModal();
}
$('#addOpen').onclick = $('#emptyAdd').onclick = openAdd;
$('#assetForm').onsubmit = async event => {
  event.preventDefault(); let ticker = $('#symbolInput').value.trim().toUpperCase().replace(/\s/g, ''); const market = $('#marketInput').value;
  ticker = ticker.replace(/\.IS$/, ''); if (!/^[A-Z0-9.^_-]{1,15}$/.test(ticker)) { toast('Enter a valid ticker symbol'); return; }
  const symbol = market === 'BIST' ? `${ticker}.IS` : ticker, old = assets.find(asset => asset.symbol === editing);
  let baseline = old?.addedPrice;
  if (!(Number(baseline) > 0) || (editing && editing !== symbol)) { const firstQuote = await getQuote(symbol); baseline = firstQuote?.price; }
  const asset = { ...(old || {}), symbol, market, currency: $('#assetCurrency').value, alert: Number($('#alertInput').value) || 0, name: old?.name || '' };
  if (Number(baseline) > 0) { asset.addedPrice = Number(baseline); asset.addedAt = old?.addedAt || new Date().toISOString(); }
  if (!Array.isArray(asset.entries)) {
    const previous = old ? position(old) : null; asset.entries = previous ? [{ type: 'addition', amount: previous.cost, price: Number(quotes[symbol]?.price) || Number(old.addedPrice) || 0 }, ...(previous.pnl > 0 ? [{ type: 'profit', amount: previous.pnl }] : previous.pnl < 0 ? [{ type: 'loss', amount: Math.abs(previous.pnl) }] : [])] : [];
    delete asset.positionMode; delete asset.shares; delete asset.cost; delete asset.invested; delete asset.pnlMode; delete asset.pnlDirection; delete asset.pnlInput;
  }
  const amount = Number($('#entryAmount').value) || 0;
  if (amount > 0) {
    if ($('#entryType').value === 'addition' && !quotes[symbol]) await getQuote(symbol);
    asset.entries.push({ type: $('#entryType').value, amount, price: $('#entryType').value === 'addition' ? Number(quotes[symbol]?.price) || Number(asset.addedPrice) || null : undefined, date: new Date().toISOString() });
  }
  if (editing && editing !== symbol) assets = assets.filter(item => item.symbol !== editing);
  const index = assets.findIndex(item => item.symbol === symbol); if (index >= 0) assets[index] = asset; else assets.push(asset);
  save(); $('#assetDialog').close(); render(); refresh(); fetchNews(symbol, ''); toast(`${symbol} saved to your list`); if (detailTicker === symbol) openAssetDetails(symbol);
};
$('#removeAsset').onclick = () => { assets = assets.filter(asset => asset.symbol !== editing); save(); $('#assetDialog').close(); render(); toast('Asset removed'); };
$('#saveBudget').onclick = () => { localStorage.setItem('quantai-budget', JSON.stringify({ amount: Number($('#budget').value) || 0, currency: $('#currency').value })); $('#budgetStatus').textContent = 'Budget saved on this device.'; render(); toast('Budget saved'); };
const budget = JSON.parse(localStorage.getItem('quantai-budget') || 'null'); if (budget) { $('#budget').value = budget.amount; $('#currency').value = budget.currency; }
if ('serviceWorker' in navigator) navigator.serviceWorker.register('/assets/sw.js').catch(() => {});
render(); refresh(); fetchNews('SPY', '#marketNews'); assets.forEach(asset => fetchNews(asset.symbol, '')); setInterval(() => { refresh(); assets.forEach(asset => fetchNews(asset.symbol, '')); }, 60000);

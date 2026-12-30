import { baseUrl, config, connect, probe, saveConfig, signIn, signOut } from './api.js';
import { esc } from './fmt.js';
import { LANGUAGES, detect, language, setLanguage, t } from './i18n.js';
import { errorMessage, powerView, rideView, ridesView, trainingView } from './views.js';

const $ = (id) => document.getElementById(id);
const view = $('view'), titleEl = $('title'), backEl = $('back'), bannerEl = $('banner'), tabsEl = $('tabs');
let routeId = 0, resizers = [], backTarget = null;

const TABS = [['rides', '🚴', 'Rides'], ['training', '📈', 'Training'], ['power', '⚡', 'Power']];

function ctxFor(id) {
  return {
    stale: () => id !== routeId,
    title: (s) => { titleEl.textContent = s; document.title = s + ' · BikeTools'; },
    back: (to) => { backTarget = to; backEl.hidden = false; },
    offline: (on) => { bannerEl.hidden = !on; bannerEl.textContent = on ? t('Offline: showing the last data saved on this phone.') : ''; },
    onResize: (fn) => resizers.push(fn),
    signedOut: () => { signOut(); location.hash = '#/connect'; },
  };
}

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const [path, query] = raw.split('?');
  return { parts: path.split('/').filter(Boolean), params: new URLSearchParams(query || '') };
}

function drawTabs(current) {
  tabsEl.hidden = !current;
  if (!current) return;
  tabsEl.innerHTML = TABS.map(([k, icon, label]) =>
    `<a href="#/${k}" ${k === current ? 'aria-current="page"' : ''}><b aria-hidden="true">${icon}</b>${esc(t(label))}</a>`).join('');
}

// --- Connect / settings ----------------------------------------------------------------------------------------

function connectView(prefill = {}) {
  const c = config();
  const sameOrigin = location.protocol.startsWith('http') && !['localhost', '127.0.0.1'].includes(location.hostname) && !window.Capacitor;
  const server = prefill.server || c.server || (sameOrigin ? location.origin : '');
  let mode = prefill.token ? 'desktop' : (c.server && baseUrl(c.server) === baseUrl(server) ? c.mode : '');
  titleEl.textContent = 'BikeTools';
  document.title = 'BikeTools';
  backEl.hidden = true; drawTabs(null); bannerEl.hidden = true;
  view.innerHTML = `
    <h2>${esc(t('Connect to your BikeTools'))}</h2>
    <p class="muted" id="intro"></p>
    <form id="f" autocomplete="on">
      <label for="server">${esc(t('Server address'))}</label>
      <input id="server" inputmode="url" autocapitalize="off" autocorrect="off" spellcheck="false" placeholder="https://biketools.example.com" value="${esc(server)}">
      <div id="tokenBox" hidden>
        <label for="token">${esc(t('Access token'))}</label>
        <input id="token" type="password" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false" placeholder="bt_…" value="${esc(prefill.token || '')}">
      </div>
      <div id="accountBox" hidden>
        <label for="email">${esc(t('E-mail'))}</label>
        <input id="email" type="email" autocomplete="username" autocapitalize="off" spellcheck="false">
        <label for="password">${esc(t('Password'))}</label>
        <input id="password" type="password" autocomplete="current-password">
      </div>
      <p class="error" id="err" role="alert" hidden></p>
      <button class="btn" id="go">${esc(t('Connect'))}</button>
    </form>
    <p class="note" id="warn" hidden>${esc(t('This address is not encrypted (http) and is not on a private network. Anyone on the way could read your data and token. Prefer a VPN such as Tailscale or an https address.'))}</p>`;
  const show = () => {
    $('tokenBox').hidden = mode !== 'desktop';
    $('accountBox').hidden = mode !== 'server';
    $('intro').textContent = mode === 'server'
      ? t('Sign in with the e-mail and password of your BikeTools account.')
      : mode === 'desktop'
        ? t('This app shows the data of your BikeTools Analyzer. Start the phone server on your computer, then create an access token in the desktop app (User corner → Phone app).')
        : t('Enter the address of your BikeTools: your own server, or your computer running the phone server.');
    $('go').textContent = mode === 'server' ? t('Sign in') : mode ? t('Connect') : t('Next');
  };
  const warn = () => {
    const b = baseUrl($('server').value);
    let risky = false;
    try {
      const u = new URL(b);
      risky = u.protocol === 'http:' && !(/^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|169\.254\.)/.test(u.hostname) || u.hostname.endsWith('.local') || u.hostname.endsWith('.ts.net') || !u.hostname.includes('.'));
    } catch { /* not a URL yet */ }
    $('warn').hidden = !risky;
  };
  let probed = mode ? baseUrl(server) : '';
  const detectMode = async () => {
    const b = baseUrl($('server').value);
    if (!b || b === probed) return;
    try { mode = await probe(b); probed = b; } catch { mode = ''; probed = ''; }
    show();
  };
  $('server').addEventListener('input', () => { warn(); if (baseUrl($('server').value) !== probed) { mode = ''; probed = ''; show(); } });
  $('server').addEventListener('change', detectMode);
  warn(); show();
  if (server && !mode) detectMode();
  $('f').addEventListener('submit', async (e) => {
    e.preventDefault();
    const err = $('err'), btn = $('go');
    err.hidden = true; btn.disabled = true; btn.textContent = t('Connecting…');
    const done = () => { btn.disabled = false; show(); };
    try {
      const srv = baseUrl($('server').value);
      if (!mode || probed !== srv) {                     // first find out what answers there, then ask for the right thing
        mode = await probe(srv); probed = srv; done();
        ($('accountBox').hidden ? $('token') : $('email')).focus();
        return;
      }
      let token;
      if (mode === 'server') token = await signIn(srv, $('email').value.trim(), $('password').value);
      else token = $('token').value.trim();
      const me = await connect(srv, token);
      saveConfig({ server: srv, token, mode });
      setLanguage(detect(me.language));
      location.hash = '#/rides';
      route();
    } catch (ex) {
      err.textContent = {
        auth: t('That token was not accepted.'),
        wrong: t('Wrong e-mail or password.'),
        unverified: t('Confirm your e-mail address first: open the link we sent you.'),
      }[ex.kind] || errorMessage(ex);
      err.hidden = false; done();
    }
  });
}

function settingsView(ctx) {
  ctx.title(t('Settings')); ctx.back('#/rides'); drawTabs(null);
  const c = config();
  view.innerHTML = `
    <div class="card"><div class="muted">${esc(t('Server address'))}</div><div style="word-break:break-all">${esc(c.server || location.origin)}</div></div>
    <label for="lang">${esc(t('Language'))}</label>
    <select id="lang">${Object.entries(LANGUAGES).map(([k, n]) => `<option value="${k}" ${k === language() ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>
    <button class="btn secondary" id="refresh">${esc(t('Check connection'))}</button>
    <p class="note" id="status" role="status"></p>
    <button class="btn secondary" id="out">${esc(c.mode === 'server' ? t('Sign out') : t('Disconnect this phone'))}</button>
    <p class="note">${esc(t('The phone app only reads your data. Uploading, editing and logging what you ate are done in the desktop app.'))}</p>`;
  $('lang').addEventListener('change', (e) => { setLanguage(e.target.value, true); route(); });
  $('refresh').addEventListener('click', async () => {
    const s = $('status'); s.textContent = '…';
    try { const me = await connect(config().server, config().token); s.textContent = t('Connected as {name}.', { name: me.name }); }
    catch (ex) { s.textContent = errorMessage(ex); }
  });
  $('out').addEventListener('click', () => { signOut(); location.hash = '#/connect'; });
}

// --- Router ----------------------------------------------------------------------------------------------------

function route() {
  const id = ++routeId;
  resizers = []; backEl.hidden = true; backTarget = null; bannerEl.hidden = true;
  const { parts, params } = parseHash();
  const ctx = ctxFor(id);
  const [page, arg] = parts;
  if (page === 'pair') {                                      // biketools://pair?server=…&token=…, or a link from the desktop app
    return connectView({ server: params.get('server') || '', token: params.get('token') || '' });
  }
  if (page === 'connect') return connectView();
  if (!config().token) { location.hash = '#/connect'; return; }
  window.scrollTo(0, 0);
  if (page === 'settings') return settingsView(ctx);
  const tab = ['rides', 'training', 'power'].includes(page) ? page : (page === 'ride' ? 'rides' : 'rides');
  drawTabs(page === 'ride' ? null : tab);
  if (page === 'ride' && /^\d+$/.test(arg || '')) return rideView(view, ctx, arg);
  if (page === 'training') return trainingView(view, ctx);
  if (page === 'power') return powerView(view, ctx);
  return ridesView(view, ctx);
}

backEl.addEventListener('click', () => { if (history.length > 1) history.back(); else location.hash = backTarget || '#/rides'; });
$('gear').addEventListener('click', () => { location.hash = '#/settings'; });
window.addEventListener('hashchange', route);
let resizeTimer;
window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => resizers.forEach((fn) => fn()), 150); });

// The Android wrapper hands over biketools://pair links.
const cap = window.Capacitor;
if (cap && cap.Plugins && cap.Plugins.App) {
  cap.Plugins.App.addListener('appUrlOpen', ({ url }) => {
    try { const u = new URL(url); if (u.host === 'pair' || u.pathname.includes('pair')) location.hash = '#/pair?' + u.searchParams.toString(); } catch { /* ignore */ }
  });
}

setLanguage(detect(null));
$('back').setAttribute('aria-label', t('Back'));
$('gear').setAttribute('aria-label', t('Settings'));
if ('serviceWorker' in navigator && location.protocol.startsWith('http') && !window.Capacitor) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
route();

// The Glownet Atlas sky: the atlas page wears the visitor's current weather
// (clear, rainy, snowy or cloudy) as its background. Clear skies show a sun by day, a moon and stars at night.
//
// Privacy: by default the place comes from the browser's time zone
// (Asia/Kolkata -> Kolkata), not from GPS or an IP lookup. Only if the visitor
// clicks "use my exact location" does the browser ask for their position.
// Weather comes from Open-Meteo (free, no key) and is cached for an hour.
// Visitors can also pick a sky themselves, or turn it off.
(function () {
  var sky = document.getElementById('atlas-sky');
  var layer = document.getElementById('atlas-weather');
  if (!sky || !layer) return;

  var label = document.getElementById('atlas-sky-label');
  var icon = document.getElementById('atlas-sky-icon');
  var toggle = document.getElementById('atlas-sky-toggle');
  var buttons = Array.prototype.slice.call(toggle.querySelectorAll('button[data-sky]'));
  var current = 'auto';
  var locate = document.getElementById('atlas-sky-locate');

  var ICONS = { clear: '☀︎', rainy: '☂︎', snowy: '❄︎', cloudy: '☁︎', off: '' };
  // 'sunny' was the old name for 'clear': saved choices and cached weather may still say it.
  var norm = function (k) { return k === 'sunny' ? 'clear' : k; };
  var CACHE_KEY = 'glownet:sky', CHOICE_KEY = 'glownet:sky-choice', HOUR = 3600 * 1000;

  function read(key) { try { return JSON.parse(localStorage.getItem(key) || 'null'); } catch (e) { return null; } }
  function write(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch (e) {} }

  // Day or night is the page's, from the visitor's clock (see _includes/head.html), not the forecast's.
  var isNight = function () { return document.documentElement.classList.contains('is-night'); };
  var painted = 'off', lastLive = null;
  function paint(kind) {
    painted = kind;
    layer.className = 'atlas-weather' + (kind && kind !== 'off' ? ' atlas-weather--' + kind : '');
    icon.textContent = kind === 'clear' && isNight() ? '☾︎' : (ICONS[kind] || '');
  }
  // Day and night switched (the toggle, or the clock passing 7pm / 6am): swap the icon and the words.
  document.addEventListener('atlas:night', function () {
    paint(painted);
    if (current === 'auto' && lastLive) label.textContent = describe(lastLive.kind, lastLive.where);
  });

  // WMO weather codes, folded into four skies.
  function kindFor(code) {
    if ([71, 73, 75, 77, 85, 86].indexOf(code) !== -1) return 'snowy';
    if ((code >= 51 && code <= 67) || (code >= 80 && code <= 82) || code >= 95) return 'rainy';
    if (code <= 1) return 'clear';
    return 'cloudy';
  }

  function getJSON(url) {
    var ctrl = window.AbortController ? new AbortController() : null;
    var timer = setTimeout(function () { if (ctrl) ctrl.abort(); }, 7000);
    return fetch(url, ctrl ? { signal: ctrl.signal } : {}).then(function (r) {
      clearTimeout(timer);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
  }

  function weatherAt(lat, lon) {
    return getJSON('https://api.open-meteo.com/v1/forecast?latitude=' + lat.toFixed(2) + '&longitude=' + lon.toFixed(2) +
      '&current=weather_code').then(function (d) {
      return { kind: kindFor(d.current.weather_code) };
    });
  }

  function cityFromTimeZone() {
    var tz = '';
    try { tz = Intl.DateTimeFormat().resolvedOptions().timeZone || ''; } catch (e) {}
    if (tz.indexOf('/') === -1 || /^Etc\//.test(tz)) return null;
    return tz.split('/').pop().replace(/_/g, ' ');
  }

  function describe(kind, place) {
    var words = { clear: isNight() ? 'Clear night' : 'Clear skies', rainy: 'Rainy', snowy: 'Snowy', cloudy: 'Cloudy' };
    return words[kind] + ' ' + place;
  }

  function show(result) {
    result.kind = norm(result.kind);
    paint(result.kind);
    lastLive = { kind: result.kind, where: result.precise ? 'where you are' : 'around ' + result.place };
    label.textContent = describe(lastLive.kind, lastLive.where);
    locate.hidden = !!result.precise;
    document.dispatchEvent(new CustomEvent('atlas:sky', { detail: result }));
  }

  function fail(text) {
    paint('off');
    label.textContent = text;
    locate.hidden = false;
  }

  function auto() {
    var cached = read(CACHE_KEY);
    if (cached && Date.now() - cached.at < HOUR) { show(cached); return; }
    var city = cityFromTimeZone();
    if (!city) { fail('Pick a sky, or use your location'); return; }
    label.textContent = 'Checking the sky around ' + city + '…';
    getJSON('https://geocoding-api.open-meteo.com/v1/search?count=1&language=en&format=json&name=' + encodeURIComponent(city))
      .then(function (g) {
        var place = g.results && g.results[0];
        if (!place) throw new Error('unknown place');
        return weatherAt(place.latitude, place.longitude).then(function (w) {
          w.place = place.name; w.at = Date.now(); w.precise = false;
          return w;
        });
      })
      .then(function (w) { write(CACHE_KEY, w); if (current === 'auto') show(w); })
      .catch(function () { if (current === 'auto') fail('Couldn\'t read the sky right now'); });
  }

  function choose(value) {
    current = value;
    buttons.forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-sky') === value ? 'true' : 'false'); });
    write(CHOICE_KEY, value);
    if (value === 'auto') { auto(); return; }
    paint(value);
    locate.hidden = true;
    label.textContent = value === 'off' ? 'Weather off' : 'You picked ' + value + ' skies';
  }

  locate.addEventListener('click', function () {
    if (!navigator.geolocation) { label.textContent = 'This browser can\'t share a location'; return; }
    label.textContent = 'Asking your browser for your location…';
    navigator.geolocation.getCurrentPosition(function (pos) {
      weatherAt(pos.coords.latitude, pos.coords.longitude).then(function (w) {
        w.place = 'you'; w.at = Date.now(); w.precise = true;
        write(CACHE_KEY, w);
        choose('auto');
      }).catch(function () { fail('Couldn\'t read the sky right now'); });
    }, function () { auto(); }, { maximumAge: HOUR, timeout: 10000 });
  });

  buttons.forEach(function (b) {
    b.addEventListener('click', function () { choose(b.getAttribute('data-sky')); });
  });

  var saved = norm(read(CHOICE_KEY));
  choose(buttons.some(function (b) { return b.getAttribute('data-sky') === saved; }) ? saved : 'auto');
  sky.hidden = false;
})();

// The Glownet Atlas — a tiny exploration game laid over the list of writing.
//
//  * Landmarks (pins) are ordinary links: clicking one always just opens it.
//  * Dotted trade routes join landmarks that share a tag.
//  * Pages a reader has visited (recorded by _layouts/default.html in their own
//    browser) lose their fog and claim their patch of land; ranks and quests follow.
//  * A cat cartographer walks the routes, and goes wherever you point.
(function () {
  var map = document.getElementById('atlas-map');
  if (!map) return;

  var NS = 'http://www.w3.org/2000/svg';
  var svg = document.getElementById('atlas-svg');
  var $ = function (id) { return document.getElementById(id); };
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Stay light: everything that moves stops while the map is off screen or the tab is hidden.
  var onScreen = true;
  function updatePaused() {
    var paused = reduceMotion || !onScreen || document.hidden;
    map.classList.toggle('is-paused', paused);
    if (svg.pauseAnimations) { if (paused) svg.pauseAnimations(); else svg.unpauseAnimations(); }
    return paused;
  }
  function isPaused() { return map.classList.contains('is-paused'); }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      onScreen = entries[0].isIntersecting;
      updatePaused();
    }).observe(map);
  }
  document.addEventListener('visibilitychange', updatePaused);
  updatePaused();

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function store(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key) || 'null') || fallback; } catch (e) { return fallback; }
  }
  function save(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) {}
  }

  // ------------------------------------------------------------ landmarks

  var explored = store('glownet:explored', []);
  var crew = store('glownet:cat', {});
  if (typeof crew.name !== 'string' || !crew.name.trim()) crew.name = 'Mocha';
  if (!Array.isArray(crew.wear)) crew.wear = ['scarf'];
  crew.wear = crew.wear.map(function (id) { return id === 'spyglass' ? 'sunglasses' : id; }); // renamed
  function updateNames() {
    Array.prototype.forEach.call(document.querySelectorAll('.js-cat-name'), function (e) { e.textContent = crew.name; });
    var hit = $('atlas-cat-hit');
    if (hit) hit.setAttribute('aria-label', 'Talk to ' + crew.name + ' the cat');
    var pat = $('atlas-portrait');
    if (pat) pat.setAttribute('aria-label', 'Pat ' + crew.name);
  }
  updateNames();
  var pins = Array.prototype.slice.call(map.querySelectorAll('.atlas-pin'));
  if (!pins.length) return;

  var nodes = pins.map(function (pin, i) {
    var tags = (pin.getAttribute('data-tags') || '').split('|').filter(Boolean);
    var path = new URL(pin.href, location.href).pathname;
    return {
      i: i,
      el: pin,
      path: path,
      x: parseFloat(pin.getAttribute('data-x')),
      y: parseFloat(pin.getAttribute('data-y')),
      region: pin.getAttribute('data-region'),
      date: pin.getAttribute('data-date') || '',
      tags: tags,
      keys: tags.map(function (t) { return t.toLowerCase(); }),
      explored: explored.indexOf(path) !== -1,
      trails: [],
      neighbours: []
    };
  });

  // ------------------------------------------------------------ trade routes

  var trailLayer = $('atlas-trails');
  var trailBetween = {};

  function arcPath(a, b) {
    var dx = b.x - a.x, dy = b.y - a.y;
    var cx = (a.x + b.x) / 2 - dy * 0.2, cy = (a.y + b.y) / 2 + dx * 0.2;
    return 'M' + a.x + ' ' + a.y + ' Q' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ' ' + b.x + ' ' + b.y;
  }

  nodes.forEach(function (a, i) {
    nodes.slice(i + 1).forEach(function (b) {
      var shared = a.keys.filter(function (k) { return b.keys.indexOf(k) !== -1; });
      if (!shared.length) return;
      var path = el('path', { d: arcPath(a, b), 'class': 'atlas__trail' }, trailLayer);
      var trail = { path: path, a: a, b: b, keys: shared };
      a.trails.push(trail); b.trails.push(trail);
      a.neighbours.push(b); b.neighbours.push(a);
      trailBetween[a.i + '-' + b.i] = trailBetween[b.i + '-' + a.i] = trail;
    });
  });

  // ------------------------------------------------------------ fog & territory

  var fog = $('atlas-fog');
  var territory = $('atlas-territory');

  nodes.forEach(function (n) {
    n.el.querySelector('.atlas-pin__status').textContent = n.explored ? '· explored' : '· uncharted';
    if (n.explored) {
      n.el.classList.add('is-explored');
      el('circle', { cx: n.x, cy: n.y - 10, r: 58, fill: 'url(#atlas-claim)' }, territory);
    } else {
      var puff = el('g', { 'class': 'atlas__fog-puff' }, fog);
      puff.style.animationDelay = (-n.i * 1.7) + 's';
      [[-14, -18, 20], [12, -24, 18], [0, -6, 17], [20, -4, 13], [-20, -2, 12]].forEach(function (c) {
        el('circle', { cx: n.x + c[0], cy: n.y + c[1], r: c[2] * 1.5, fill: 'url(#atlas-fog-fill)' }, puff);
      });
    }
  });

  // ------------------------------------------------------------ rank, log & quests

  var exploredCount = nodes.filter(function (n) { return n.explored; }).length;
  var total = nodes.length;

  function rankFor(count) {
    if (count >= total) return 'Cartographer';
    if (count >= Math.ceil(total * 0.6)) return 'Captain';
    if (count >= 3) return 'Navigator';
    if (count >= 1) return 'Deckhand';
    return 'Stowaway';
  }

  $('atlas-log-count').textContent = exploredCount;
  $('atlas-log-total').textContent = total;
  $('atlas-log-rank').textContent = rankFor(exploredCount);
  var dots = $('atlas-log-dots');
  nodes.slice().sort(function (a, b) { return a.explored === b.explored ? 0 : a.explored ? -1 : 1; })
    .forEach(function (n) {
      var d = document.createElement('span');
      d.className = 'atlas__log-dot' + (n.explored ? ' is-on' : '');
      dots.appendChild(d);
    });

  // A route is "run" when every landmark on it has been explored.
  var routeTags = {};
  nodes.forEach(function (n) {
    n.keys.forEach(function (k, j) {
      (routeTags[k] = routeTags[k] || { label: n.tags[j], nodes: [] }).nodes.push(n);
    });
  });
  var routes = Object.keys(routeTags).map(function (k) { return routeTags[k]; })
    .filter(function (r) { return r.nodes.length > 1; })
    .sort(function (a, b) { return b.nodes.length - a.nodes.length || a.label.localeCompare(b.label); });

  var regionsSeen = {};
  nodes.forEach(function (n) { if (n.explored) regionsSeen[n.region] = true; });
  var regionCount = {};
  nodes.forEach(function (n) { regionCount[n.region] = true; });

  var quests = [
    { id: 'landing', name: 'First landing', hint: 'Read any landmark', reward: 'a pair of sunglasses', done: exploredCount >= 1 },
    { id: 'hopper', name: 'Island hopper', hint: 'Read something on every island', reward: "a captain's hat",
      done: Object.keys(regionCount).every(function (r) { return regionsSeen[r]; }) },
    { id: 'runner', name: 'Route runner', hint: 'Read every stop on one trade route', reward: 'a lantern',
      done: routes.some(function (r) { return r.nodes.every(function (n) { return n.explored; }); }) },
    { id: 'cartographer', name: 'Cartographer', hint: 'Lift the fog from the whole map', reward: 'a crown', done: exploredCount >= total }
  ];

  // How close the reader is to each quest, in words.
  var regionNames = {};
  nodes.forEach(function (n) { regionNames[n.region] = n.el.querySelector('.atlas-pin__region').textContent; });
  var islandsLeft = Object.keys(regionCount).filter(function (r) { return !regionsSeen[r]; })
    .map(function (r) { return regionNames[r]; });
  var bestRoute = routes.map(function (r) {
    return { label: r.label, read: r.nodes.filter(function (n) { return n.explored; }).length, stops: r.nodes.length };
  }).sort(function (a, b) { return (b.read / b.stops) - (a.read / a.stops) || b.read - a.read; })[0];
  var progress = {
    landing: 'You haven\'t read any landmark yet. Any one will do.',
    hopper: (Object.keys(regionCount).length - islandsLeft.length) + ' of ' + Object.keys(regionCount).length +
      ' islands visited. Still to visit: ' + islandsLeft.join(', ') + '.',
    runner: bestRoute ? 'Closest so far: the ' + bestRoute.label + ' route, ' + bestRoute.read + ' of ' + bestRoute.stops + ' stops read.' : '',
    cartographer: exploredCount + ' of ' + total + ' landmarks explored. ' + (total - exploredCount) + ' still under fog.'
  };

  var questList = $('atlas-quests');
  var seenBadges = store('glownet:quests', []);
  var fresh = [];
  quests.forEach(function (q) {
    var li = document.createElement('li');
    li.className = 'atlas__quest' + (q.done ? ' is-done' : '');
    li.title = q.hint;
    li.innerHTML = '<span class="atlas__quest-seal" aria-hidden="true"></span><span class="atlas__quest-name"></span>' +
      '<span class="atlas__quest-hint"></span>';
    li.querySelector('.atlas__quest-name').textContent = q.name;
    li.querySelector('.atlas__quest-hint').textContent = q.done ? 'complete · ' + q.reward + ' found' : q.hint + ' · wins ' + q.reward;
    questList.appendChild(li);
    if (q.done && seenBadges.indexOf(q.id) === -1) { fresh.push(q); seenBadges.push(q.id); }
  });
  if (fresh.length) {
    save('glownet:quests', seenBadges);
    var toast = $('atlas-toast');
    toast.textContent = 'Quest complete: ' + fresh.map(function (q) { return q.name; }).join(' · ') +
      ' — ' + crew.name + ' found ' + fresh.map(function (q) { return q.reward; }).join(' and ') + '!';
    toast.hidden = false;
    setTimeout(function () { toast.classList.add('is-shown'); }, 600);
    setTimeout(function () { toast.classList.remove('is-shown'); }, 5200);
  }

  // ------------------------------------------------------------ highlighting

  var activeRoute = null;

  function light(node, on) {
    map.classList.toggle('is-focusing', on);
    node.el.classList.toggle('is-active', on);
    node.trails.forEach(function (t) { t.path.classList.toggle('is-lit', on); });
    node.neighbours.forEach(function (n) { n.el.classList.toggle('is-linked', on); });
  }

  nodes.forEach(function (node) {
    var enter = function () { light(node, true); cat.goTo(node, true); };
    var leave = function () { light(node, false); };
    node.el.addEventListener('mouseenter', enter);
    node.el.addEventListener('focus', enter);
    node.el.addEventListener('mouseleave', leave);
    node.el.addEventListener('blur', leave);
  });

  var routeBar = $('atlas-routes');
  routes.slice(0, 9).forEach(function (route) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'atlas__route';
    b.setAttribute('aria-pressed', 'false');
    b.innerHTML = '<span></span><small></small>';
    b.firstChild.textContent = route.label;
    b.lastChild.textContent = route.nodes.length;
    b.addEventListener('click', function () { showRoute(activeRoute === route ? null : route); });
    route.button = b;
    routeBar.appendChild(b);
  });
  if (routes.length) routeBar.hidden = false;

  function showRoute(route) {
    activeRoute = route;
    map.classList.toggle('is-routing', !!route);
    routes.forEach(function (r) { if (r.button) r.button.setAttribute('aria-pressed', r === route ? 'true' : 'false'); });
    var key = route && route.label.toLowerCase();
    nodes.forEach(function (n) { n.el.classList.toggle('is-on-route', !!route && n.keys.indexOf(key) !== -1); });
    nodes.forEach(function (n) {
      n.trails.forEach(function (t) { t.path.classList.toggle('is-route', !!route && t.keys.indexOf(key) !== -1); });
    });
    if (route) cat.goTo(route.nodes[0], true);
  }

  // Plant a little flag on the newest landmark.
  var newest = nodes.reduce(function (best, n) { return n.date > best.date ? n : best; }, nodes[0]);
  newest.el.classList.add('atlas-pin--newest');

  // ------------------------------------------------------------ the cat cartographer

  var needle = $('atlas-needle');
  var paws = $('atlas-paws');
  var COMPASS = { x: 42, y: 44 };
  var SPEED = 75; // map units per second
  var SIT = { x: 20, y: 4 }; // the cat sits beside a pin, not on it

  // Draws the cat (with every wardrobe piece, hidden until worn) into an SVG
  // group. Used twice: the small cartographer on the map and the big portrait.
  function drawCat(g) {
    var flip = el('g', {}, g); // faces left/right
    var body = el('g', { 'class': 'atlas__cat-body' }, flip); // bobs while walking
    var k = 1.8;
    function s(n) { return (n * k).toFixed(2); }
    g.insertBefore(el('ellipse', { cx: 0, cy: s(7), rx: s(8), ry: s(1.8), 'class': 'atlas__cat-shadow' }), flip);
    el('path', { d: 'M' + s(7) + ' ' + s(3) + ' Q' + s(13) + ' ' + s(3) + ' ' + s(12) + ' ' + s(-3), 'class': 'atlas__cat-tail' }, body);
    el('path', { d: 'M' + s(-6) + ' ' + s(-4) + ' L' + s(-3) + ' ' + s(-9) + ' L' + s(-1) + ' ' + s(-3) + ' Z', 'class': 'atlas__cat-fur' }, body);
    el('path', { d: 'M' + s(6) + ' ' + s(-4) + ' L' + s(3) + ' ' + s(-9) + ' L' + s(1) + ' ' + s(-3) + ' Z', 'class': 'atlas__cat-fur' }, body);
    el('ellipse', { cx: 0, cy: s(1), rx: s(7.5), ry: s(6), 'class': 'atlas__cat-fur' }, body);
    var eyes = el('g', { 'class': 'atlas__cat-eyes' }, body);
    el('circle', { cx: s(-2.6), cy: s(0.5), r: 1.3, 'class': 'atlas__cat-eye' }, eyes);
    el('circle', { cx: s(2.6), cy: s(0.5), r: 1.3, 'class': 'atlas__cat-eye' }, eyes);
    el('path', { d: 'M' + s(-3.8) + ' ' + s(0.8) + ' h' + s(2.4) + ' M' + s(1.4) + ' ' + s(0.8) + ' h' + s(2.4), 'class': 'atlas__cat-shut' }, body);

    // The wardrobe. Each piece is a few plain shapes; CSS shows what is worn.
    function wear(id) { return el('g', { 'class': 'atlas__wear atlas__wear--' + id }, body); }
    el('path', { d: 'M' + s(-6) + ' ' + s(4.5) + ' Q0 ' + s(7.5) + ' ' + s(6) + ' ' + s(4.5), 'class': 'atlas__cat-scarf' }, wear('scarf'));
    var shades = wear('sunglasses');
    el('path', { d: 'M' + s(-6.8) + ' ' + s(-0.4) + ' H' + s(6.8), 'class': 'atlas__shades-arm' }, shades);
    el('rect', { x: s(-4.9), y: s(-1.1), width: s(4.1), height: s(2.9), rx: s(1.1), 'class': 'atlas__shades-lens' }, shades);
    el('rect', { x: s(0.8), y: s(-1.1), width: s(4.1), height: s(2.9), rx: s(1.1), 'class': 'atlas__shades-lens' }, shades);
    el('path', { d: 'M' + s(-4.1) + ' ' + s(-0.3) + ' l' + s(1.2) + ' ' + s(-0.5) + ' M' + s(1.6) + ' ' + s(-0.3) + ' l' + s(1.2) + ' ' + s(-0.5), 'class': 'atlas__shades-glint' }, shades);
    var hat = wear('hat');
    el('path', { d: 'M' + s(-5) + ' ' + s(-5.5) + ' Q0 ' + s(-12.5) + ' ' + s(5) + ' ' + s(-5.5) + ' Z', 'class': 'atlas__hat' }, hat);
    el('path', { d: 'M' + s(-4.6) + ' ' + s(-7) + ' H' + s(4.6), 'class': 'atlas__hat-band' }, hat);
    el('ellipse', { cx: 0, cy: s(-5.4), rx: s(7.5), ry: s(1.3), 'class': 'atlas__hat-brim' }, hat);
    var lantern = wear('lantern');
    el('circle', { cx: s(-12), cy: s(4), r: s(5.5), 'class': 'atlas__lantern-glow' }, lantern);
    el('path', { d: 'M' + s(-14) + ' ' + s(1.5) + ' Q' + s(-12) + ' ' + s(-1.5) + ' ' + s(-10) + ' ' + s(1.5), 'class': 'atlas__lantern-handle' }, lantern);
    el('rect', { x: s(-14), y: s(1.5), width: s(4), height: s(5), rx: 1, 'class': 'atlas__lantern' }, lantern);
    el('path', { d: 'M' + s(-5) + ' ' + s(-5.5) + ' L' + s(-5.6) + ' ' + s(-11.5) + ' L' + s(-2.6) + ' ' + s(-8.4) + ' L0 ' + s(-12.6) +
      ' L' + s(2.6) + ' ' + s(-8.4) + ' L' + s(5.6) + ' ' + s(-11.5) + ' L' + s(5) + ' ' + s(-5.5) + ' Z', 'class': 'atlas__crown' }, wear('crown'));
    return { flip: flip, body: body };
  }

  // The big portrait in the dressing room: same cat, drawn once, facing the text.
  var portraitCat = $('atlas-portrait-cat');
  if (portraitCat) drawCat(portraitCat).flip.setAttribute('transform', 'scale(-1 1)');

  var cat = (function () {
    var g = $('atlas-cat');
    var drawn = drawCat(g), flip = drawn.flip;

    var zzz = el('text', { x: 13, y: -20, 'class': 'atlas__cat-zzz' }, g);
    zzz.textContent = 'z z';
    var hitEl = $('atlas-cat-hit'), bubble = $('atlas-bubble'), bubbleTimer = null;

    var at = newest, pos = { x: newest.x + SIT.x, y: newest.y + SIT.y };
    var facing = -1, walkId = 0, idleTimer = null, sinceStep = 0, stepSide = 1;
    var NAP_AFTER = 45000, lastActive = Date.now(), sleeping = false;

    function render() {
      g.setAttribute('transform', 'translate(' + pos.x.toFixed(1) + ' ' + pos.y.toFixed(1) + ')');
      flip.setAttribute('transform', 'scale(' + facing + ' 1)');
      var ang = Math.atan2(pos.x - COMPASS.x, -(pos.y - COMPASS.y)) * 180 / Math.PI;
      needle.setAttribute('transform', 'rotate(' + ang.toFixed(1) + ')');
      var left = (pos.x / 9).toFixed(2) + '%', top = (pos.y / 5.6).toFixed(2) + '%';
      hitEl.style.left = left; hitEl.style.top = top;
      if (!bubble.hidden) placeBubble();
    }

    function placeBubble() {
      bubble.style.left = (pos.x / 9).toFixed(2) + '%';
      bubble.style.top = (pos.y / 5.6).toFixed(2) + '%';
      bubble.classList.toggle('is-east', pos.x > 740);
      bubble.classList.toggle('is-west', pos.x < 160);
      bubble.classList.toggle('is-below', pos.y < 110);
    }

    function say(text, ms) {
      clearTimeout(bubbleTimer);
      bubble.textContent = text;
      bubble.hidden = false;
      placeBubble();
      bubbleTimer = setTimeout(function () { bubble.hidden = true; }, ms || 3600);
    }

    // Naps: after a while with nobody around the cat curls up, and nothing
    // runs until the reader comes back.
    function nap() {
      sleeping = true;
      clearTimeout(idleTimer);
      g.classList.add('is-sleeping');
    }
    function wake() {
      lastActive = Date.now();
      if (!sleeping) return;
      sleeping = false;
      g.classList.remove('is-sleeping');
      idle(0);
    }

    function pawPrint(dx, dy) {
      var len = Math.hypot(dx, dy) || 1;
      var ox = -dy / len * 3 * stepSide, oy = dx / len * 3 * stepSide;
      stepSide = -stepSide;
      el('ellipse', { cx: (pos.x + ox).toFixed(1), cy: (pos.y + 7 + oy).toFixed(1), rx: 1.7, ry: 1.3, 'class': 'atlas__paw' }, paws)
        .addEventListener('animationend', function (e) { e.target.remove(); });
    }

    // A function from t in [0,1] to a point: along a trade route if one joins
    // the two landmarks, else a straight beeline from wherever the cat stands.
    function routeTo(target) {
      var trail = at && trailBetween[at.i + '-' + target.i];
      if (trail) {
        var p = trail.path, L = p.getTotalLength(), reverse = trail.a !== at;
        return { length: L, at: function (t) {
          var pt = p.getPointAtLength((reverse ? 1 - t : t) * L);
          return { x: pt.x + SIT.x, y: pt.y + SIT.y };
        } };
      }
      var from = { x: pos.x, y: pos.y }, to = { x: target.x + SIT.x, y: target.y + SIT.y };
      return { length: Math.hypot(to.x - from.x, to.y - from.y), at: function (t) {
        return { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t };
      } };
    }

    function goTo(target, byReader) {
      if (byReader) wake();
      clearTimeout(idleTimer);
      if (reduceMotion) { at = target; pos = { x: target.x + SIT.x, y: target.y + SIT.y }; render(); return; }
      if (at === target && !g.classList.contains('is-walking')) { idle(byReader ? 7000 : 0); return; }
      var route = routeTo(target), id = ++walkId;
      var duration = Math.min(Math.max(route.length / SPEED, 0.5), 6) * 1000;
      var start = null;
      at = null;
      g.classList.add('is-walking');
      function frame(now) {
        if (id !== walkId) return;
        if (start === null) start = now;
        var t = Math.min((now - start) / duration, 1);
        var eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        var next = route.at(eased);
        var dx = next.x - pos.x, dy = next.y - pos.y;
        if (Math.abs(dx) > 0.05) facing = dx < 0 ? -1 : 1;
        sinceStep += Math.hypot(dx, dy);
        pos = next;
        if (sinceStep > 12) { sinceStep = 0; pawPrint(dx, dy); }
        render();
        if (t < 1) { requestAnimationFrame(frame); return; }
        at = target;
        g.classList.remove('is-walking');
        if (!byReader && !target.explored && Math.random() < 0.3) say('Ooh, uncharted!', 2400);
        idle(byReader ? 7000 : 0);
      }
      requestAnimationFrame(frame);
    }

    // Left alone, the cat wanders: along a route if it can, preferring
    // places nobody has read yet, otherwise to somewhere on the same island.
    function idle(extra) {
      clearTimeout(idleTimer);
      idleTimer = setTimeout(function () {
        if (Date.now() - lastActive > NAP_AFTER) { nap(); return; }
        if (isPaused() || !at) { idle(0); return; }
        var options = at.neighbours.length ? at.neighbours : nodes.filter(function (n) { return n !== at && n.region === at.region; });
        if (!options.length) options = nodes.filter(function (n) { return n !== at; });
        var unread = options.filter(function (n) { return !n.explored; });
        var pool = unread.length && Math.random() < 0.6 ? unread : options;
        if (pool.length) goTo(pool[Math.floor(Math.random() * pool.length)], false);
      }, 2600 + Math.random() * 2600 + extra);
    }

    function dress(list) {
      [g, portraitCat].forEach(function (who) {
        if (!who) return;
        ['scarf', 'sunglasses', 'hat', 'lantern', 'crown'].forEach(function (id) {
          who.classList.toggle('wear-' + id, list.indexOf(id) !== -1);
        });
      });
    }

    map.addEventListener('pointermove', wake, { passive: true });
    map.addEventListener('focusin', wake);

    dress(crew.wear);
    render();
    if (!reduceMotion) idle(800);
    return { goTo: goTo, say: say, wake: wake, dress: dress, isSleeping: function () { return sleeping; } };
  })();

  // ------------------------------------------------------------ ship's log

  var byPath = {};
  nodes.forEach(function (n) { byPath[n.path] = n; });

  // Anything that names a landmark (a log entry, the next voyage) lights its
  // pin and sends the cat there when you point at it.
  function pointsAt(link, node) {
    var on = function () { light(node, true); cat.goTo(node, true); };
    var off = function () { light(node, false); };
    link.addEventListener('mouseenter', on);
    link.addEventListener('focus', on);
    link.addEventListener('mouseleave', off);
    link.addEventListener('blur', off);
  }

  Array.prototype.forEach.call(document.querySelectorAll('.atlas-ledger__entry'), function (li) {
    var a = li.querySelector('a');
    var node = byPath[new URL(a.href, location.href).pathname];
    if (!node) return;
    if (node.explored) li.classList.add('is-explored');
    pointsAt(a, node);
  });

  // ------------------------------------------------------------ next voyage
  // Like expanding a border: suggest an unread landmark next to land already
  // claimed; a first-time visitor is pointed at the newest piece.

  var unread = nodes.filter(function (n) { return !n.explored; });
  var frontier = unread.filter(function (n) { return n.neighbours.some(function (m) { return m.explored; }); });
  var byNewest = function (a, b) { return a.date < b.date ? 1 : -1; };
  var voyage = $('atlas-voyage');
  var voyageLink = $('atlas-voyage-link');
  var voyageWhy = $('atlas-voyage-why');
  var next = (frontier.length ? frontier : unread).sort(byNewest)[0];
  if (next) {
    voyageLink.href = next.el.href;
    voyageLink.textContent = next.el.querySelector('.atlas-pin__title').textContent + ' →';
    voyageWhy.innerHTML = '<span class="js-cat-name"></span> suggests it: ' + (frontier.length ? 'it borders land you have claimed'
      : exploredCount ? 'uncharted waters' : 'the newest landmark, a good place to land');
    updateNames();
    pointsAt(voyageLink, next);
  } else {
    voyageLink.removeAttribute('href');
    voyageLink.textContent = 'Every landmark is charted.';
    voyageWhy.textContent = 'New land appears whenever something new is written.';
  }
  voyage.hidden = false;

  // ------------------------------------------------------------ message in a bottle

  var bottle = $('atlas-bottle');
  var tpl = $('atlas-bottle-notes');
  if (bottle && tpl) {
    var notes = Array.prototype.slice.call(tpl.content.querySelectorAll('a')).filter(function (a) {
      return a.textContent.trim();
    });
    var note = $('atlas-note'), last = -1;
    var closeNote = function () { note.hidden = true; bottle.setAttribute('aria-expanded', 'false'); };
    if (!notes.length) bottle.hidden = true;
    bottle.addEventListener('click', function (e) {
      e.stopPropagation();
      if (!note.hidden) { closeNote(); return; }
      var pick = Math.floor(Math.random() * notes.length);
      if (notes.length > 1 && pick === last) pick = (pick + 1) % notes.length;
      last = pick;
      $('atlas-note-text').textContent = '“' + notes[pick].textContent.trim() + '”';
      var link = $('atlas-note-link');
      link.href = notes[pick].getAttribute('href');
      link.textContent = 'from “' + notes[pick].getAttribute('data-title') + '” →';
      note.hidden = false;
      bottle.setAttribute('aria-expanded', 'true');
    });
    document.addEventListener('click', function (e) { if (!note.hidden && !note.contains(e.target)) closeNote(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !note.hidden) { closeNote(); bottle.focus(); } });
  }
  // ------------------------------------------------------------ easter egg: X marks the spot

  var xBtn = $('atlas-x'), xNote = $('atlas-x-note');
  if (xBtn && xNote) {
    var closeX = function () { xNote.hidden = true; xBtn.setAttribute('aria-expanded', 'false'); };
    xBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      if (!xNote.hidden) { closeX(); return; }
      xNote.hidden = false;
      xBtn.setAttribute('aria-expanded', 'true');
      xBtn.classList.add('is-found');
    });
    document.addEventListener('click', function (e) { if (!xNote.hidden && !xNote.contains(e.target)) closeX(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !xNote.hidden) { closeX(); xBtn.focus(); } });
  }
  // ------------------------------------------------------------ the crew: name, chatter, wardrobe

  var chatter = 0;
  $('atlas-cat-hit').addEventListener('click', function () {
    if (cat.isSleeping()) { cat.wake(); cat.say('Mrrp? Oh! I was dreaming of coffee.'); return; }
    var nextTitle = next && next.el.querySelector('.atlas-pin__title').textContent;
    var lines = [
      'Mrrp! I\'m ' + crew.name + ', your cartographer.',
      nextTitle ? 'Still foggy over “' + nextTitle + '”. Shall we?' : 'We\'ve charted it all. I\'m very proud of us.',
      'Pick a trade route below and I\'ll walk it with you.',
      'Something is floating out at sea… a bottle?',
      'Every piece you read is land we keep.',
      'I smell coffee… wrong map.',
      'I buried something off the west coast. Don\'t tell anyone.'
    ];
    cat.say(lines[chatter % lines.length]);
    chatter++;
  });

  var portrait = $('atlas-portrait');
  var pats = 0;
  portrait.addEventListener('click', function () {
    portrait.classList.remove('is-hopping');
    void portrait.offsetWidth; // restart the hop
    portrait.classList.add('is-hopping');
    var purrs = ['Prrrr.', 'Mrrp!', 'Again! Again!', 'Prrrrrrrr…', 'I\'m very handsome, yes.'];
    cat.wake();
    cat.say(purrs[pats++ % purrs.length], 1800);
  });

  var WARDROBE = [
    { id: 'scarf', label: 'Scarf', quest: null },
    { id: 'sunglasses', label: 'Sunglasses', quest: 'landing' },
    { id: 'hat', label: 'Captain\'s hat', quest: 'hopper' },
    { id: 'lantern', label: 'Lantern', quest: 'runner' },
    { id: 'crown', label: 'Crown', quest: 'cartographer' }
  ];
  var questById = {};
  quests.forEach(function (q) { questById[q.id] = q; });
  var unlocked = function (item) { return !item.quest || questById[item.quest].done; };
  crew.wear = crew.wear.filter(function (id) {
    return WARDROBE.some(function (item) { return item.id === id && unlocked(item); });
  });
  cat.dress(crew.wear);

  var wardrobe = $('atlas-wardrobe');
  WARDROBE.forEach(function (item) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'atlas__garment';
    b.textContent = item.label;
    if (unlocked(item)) {
      b.setAttribute('aria-pressed', crew.wear.indexOf(item.id) !== -1 ? 'true' : 'false');
      b.addEventListener('click', function () {
        var on = crew.wear.indexOf(item.id) === -1;
        crew.wear = crew.wear.filter(function (id) {
          // one thing on the head at a time
          return id !== item.id && !(on && (item.id === 'hat' || item.id === 'crown') && (id === 'hat' || id === 'crown'));
        });
        if (on) crew.wear.push(item.id);
        save('glownet:cat', crew);
        cat.dress(crew.wear);
        Array.prototype.forEach.call(wardrobe.children, function (c, i) {
          if (c.hasAttribute('aria-pressed')) c.setAttribute('aria-pressed', crew.wear.indexOf(WARDROBE[i].id) !== -1 ? 'true' : 'false');
        });
        if (on) {
          cat.say(item.id === 'crown' ? 'Bow before the Cartographer.' : 'How do I look?', 2200);
          portrait.classList.remove('is-hopping');
          void portrait.offsetWidth;
          portrait.classList.add('is-hopping');
        }
      });
    } else {
      var q = questById[item.quest];
      var wrap = document.createElement('span');
      wrap.className = 'atlas__garment-wrap';
      var tip = document.createElement('span');
      tip.className = 'atlas__tip';
      tip.id = 'atlas-tip-' + item.id;
      tip.setAttribute('role', 'tooltip');
      tip.innerHTML = '<b class="atlas__tip-head"></b><span class="atlas__tip-how"></span><span class="atlas__tip-progress"></span>';
      tip.querySelector('.atlas__tip-head').textContent = 'Locked';
      tip.querySelector('.atlas__tip-how').textContent = 'Complete the “' + q.name + '” quest: ' + q.hint.toLowerCase() + '.';
      tip.querySelector('.atlas__tip-progress').textContent = progress[q.id] || '';
      b.classList.add('is-locked');
      b.setAttribute('aria-disabled', 'true');
      b.setAttribute('aria-describedby', tip.id);
      var preview = function (on) { if (portraitCat) portraitCat.classList.toggle('preview-' + item.id, on); };
      b.addEventListener('mouseenter', function () { preview(true); });
      b.addEventListener('mouseleave', function () { preview(false); });
      b.addEventListener('focus', function () { preview(true); });
      b.addEventListener('blur', function () { preview(false); });
      b.addEventListener('click', function () { cat.say('Not yet! We need the “' + q.name + '” quest first.', 2600); });
      wrap.appendChild(b);
      wrap.appendChild(tip);
      b = wrap;
    }
    wardrobe.appendChild(b);
  });

  var renameBtn = $('atlas-rename'), form = $('atlas-rename-form'), input = $('atlas-name-input');
  function closeRename() { form.hidden = true; renameBtn.hidden = false; renameBtn.setAttribute('aria-expanded', 'false'); }
  renameBtn.addEventListener('click', function () {
    form.hidden = false;
    renameBtn.hidden = true;
    renameBtn.setAttribute('aria-expanded', 'true');
    input.value = crew.name;
    input.focus();
    input.select();
  });
  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var name = input.value.replace(/\s+/g, ' ').trim().slice(0, 16);
    crew.name = name || 'Mocha';
    save('glownet:cat', crew);
    updateNames();
    closeRename();
    renameBtn.focus();
    cat.say(crew.name + '? I love it.', 2600);
  });
  input.addEventListener('keydown', function (e) { if (e.key === 'Escape') { closeRename(); renameBtn.focus(); } });
  $('atlas-crew').hidden = false;

  // The cat remarks on the visitor's weather once per visit (see atlas-weather.js).
  var remarked = false;
  document.addEventListener('atlas:sky', function (e) {
    if (remarked) return;
    remarked = true;
    var w = e.detail, where = w.precise ? 'where you are' : 'around ' + w.place;
    var lines = {
      clear: document.documentElement.classList.contains('is-night') ? 'Clear skies ' + where + '. Good night for stargazing.' : 'Sunny ' + where + '! Sunglasses on.',
      rainy: 'Rainy ' + where + '. Perfect reading weather.',
      snowy: 'Snow ' + where + '! I\'ll keep my paws warm.',
      cloudy: 'Grey skies ' + where + '. Cosy.'
    };
    setTimeout(function () { cat.say(lines[w.kind], 3800); }, 1500);
  });
})();

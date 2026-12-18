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
    { id: 'landing', name: 'First landing', hint: 'Read any landmark', done: exploredCount >= 1 },
    { id: 'hopper', name: 'Island hopper', hint: 'Read something on every island',
      done: Object.keys(regionCount).every(function (r) { return regionsSeen[r]; }) },
    { id: 'runner', name: 'Route runner', hint: 'Read every stop on one trade route',
      done: routes.some(function (r) { return r.nodes.every(function (n) { return n.explored; }); }) },
    { id: 'cartographer', name: 'Cartographer', hint: 'Lift the fog from the whole map', done: exploredCount >= total }
  ];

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
    li.querySelector('.atlas__quest-hint').textContent = q.done ? 'complete' : q.hint;
    questList.appendChild(li);
    if (q.done && seenBadges.indexOf(q.id) === -1) { fresh.push(q); seenBadges.push(q.id); }
  });
  if (fresh.length) {
    save('glownet:quests', seenBadges);
    var toast = $('atlas-toast');
    toast.textContent = 'Quest complete: ' + fresh.map(function (q) { return q.name; }).join(' · ');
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
  var SIT = { x: 15, y: 3 }; // the cat sits beside a pin, not on it

  var cat = (function () {
    var g = $('atlas-cat');
    var flip = el('g', {}, g); // faces left/right
    var body = el('g', { 'class': 'atlas__cat-body' }, flip); // bobs while walking
    var k = 1.25;
    function s(n) { return (n * k).toFixed(2); }
    el('path', { d: 'M' + s(7) + ' ' + s(3) + ' Q' + s(13) + ' ' + s(3) + ' ' + s(12) + ' ' + s(-3), 'class': 'atlas__cat-tail' }, body);
    el('path', { d: 'M' + s(-6) + ' ' + s(-4) + ' L' + s(-3) + ' ' + s(-9) + ' L' + s(-1) + ' ' + s(-3) + ' Z', 'class': 'atlas__cat-fur' }, body);
    el('path', { d: 'M' + s(6) + ' ' + s(-4) + ' L' + s(3) + ' ' + s(-9) + ' L' + s(1) + ' ' + s(-3) + ' Z', 'class': 'atlas__cat-fur' }, body);
    el('ellipse', { cx: 0, cy: s(1), rx: s(7.5), ry: s(6), 'class': 'atlas__cat-fur' }, body);
    el('path', { d: 'M' + s(-6) + ' ' + s(4.5) + ' Q0 ' + s(7.5) + ' ' + s(6) + ' ' + s(4.5), 'class': 'atlas__cat-scarf' }, body);
    el('circle', { cx: s(-2.6), cy: s(0.5), r: 1.1, 'class': 'atlas__cat-eye' }, body);
    el('circle', { cx: s(2.6), cy: s(0.5), r: 1.1, 'class': 'atlas__cat-eye' }, body);

    var at = newest, pos = { x: newest.x + SIT.x, y: newest.y + SIT.y };
    var facing = -1, walkId = 0, idleTimer = null, sinceStep = 0, stepSide = 1;

    function render() {
      g.setAttribute('transform', 'translate(' + pos.x.toFixed(1) + ' ' + pos.y.toFixed(1) + ')');
      flip.setAttribute('transform', 'scale(' + facing + ' 1)');
      var ang = Math.atan2(pos.x - COMPASS.x, -(pos.y - COMPASS.y)) * 180 / Math.PI;
      needle.setAttribute('transform', 'rotate(' + ang.toFixed(1) + ')');
    }

    function pawPrint(dx, dy) {
      var len = Math.hypot(dx, dy) || 1;
      var ox = -dy / len * 3 * stepSide, oy = dx / len * 3 * stepSide;
      stepSide = -stepSide;
      el('ellipse', { cx: (pos.x + ox).toFixed(1), cy: (pos.y + 5 + oy).toFixed(1), rx: 1.6, ry: 1.2, 'class': 'atlas__paw' }, paws)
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
        if (sinceStep > 11) { sinceStep = 0; pawPrint(dx, dy); }
        render();
        if (t < 1) { requestAnimationFrame(frame); return; }
        at = target;
        g.classList.remove('is-walking');
        idle(byReader ? 7000 : 0);
      }
      requestAnimationFrame(frame);
    }

    // Left alone, the cat wanders: along a route if it can, preferring
    // places nobody has read yet, otherwise to somewhere on the same island.
    function idle(extra) {
      clearTimeout(idleTimer);
      idleTimer = setTimeout(function () {
        if (isPaused() || !at) { idle(0); return; }
        var options = at.neighbours.length ? at.neighbours : nodes.filter(function (n) { return n !== at && n.region === at.region; });
        if (!options.length) options = nodes.filter(function (n) { return n !== at; });
        var unread = options.filter(function (n) { return !n.explored; });
        var pool = unread.length && Math.random() < 0.6 ? unread : options;
        if (pool.length) goTo(pool[Math.floor(Math.random() * pool.length)], false);
      }, 2600 + Math.random() * 2600 + extra);
    }

    render();
    if (!reduceMotion) idle(800);
    return { goTo: goTo };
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
    voyageWhy.textContent = frontier.length ? 'it borders land you have claimed'
      : exploredCount ? 'uncharted waters' : 'the newest landmark: a good place to land';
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
})();

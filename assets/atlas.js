// The Glownet Atlas: draws dotted routes between landmarks that share a tag,
// lights up a landmark's routes on hover/focus, and flags the newest piece.
(function () {
  var map = document.getElementById('atlas-map');
  if (!map) return;

  var NS = 'http://www.w3.org/2000/svg';
  var trailLayer = document.getElementById('atlas-trails');
  var pins = Array.prototype.slice.call(map.querySelectorAll('.atlas-pin'));
  if (!pins.length) return;

  var nodes = pins.map(function (pin) {
    var tags = (pin.getAttribute('data-tags') || '').split('|').filter(Boolean);
    return {
      el: pin,
      x: parseFloat(pin.getAttribute('data-x')),
      y: parseFloat(pin.getAttribute('data-y')),
      date: pin.getAttribute('data-date') || '',
      tags: tags,
      trails: [],
      neighbours: []
    };
  });

  function sharesTag(a, b) {
    for (var i = 0; i < a.tags.length; i++) {
      if (b.tags.indexOf(a.tags[i]) !== -1) return true;
    }
    return false;
  }

  // A gentle arc: bend each route sideways by a fifth of its length.
  function arc(a, b) {
    var mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    var dx = b.x - a.x, dy = b.y - a.y;
    var cx = mx - dy * 0.2, cy = my + dx * 0.2;
    return 'M' + a.x + ' ' + a.y + ' Q' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ' ' + b.x + ' ' + b.y;
  }

  for (var i = 0; i < nodes.length; i++) {
    for (var j = i + 1; j < nodes.length; j++) {
      var a = nodes[i], b = nodes[j];
      if (!sharesTag(a, b)) continue;
      var path = document.createElementNS(NS, 'path');
      path.setAttribute('d', arc(a, b));
      path.setAttribute('class', 'atlas__trail');
      trailLayer.appendChild(path);
      a.trails.push(path); b.trails.push(path);
      a.neighbours.push(b); b.neighbours.push(a);
    }
  }

  function light(node, on) {
    map.classList.toggle('is-focusing', on);
    node.el.classList.toggle('is-active', on);
    node.trails.forEach(function (t) { t.classList.toggle('is-lit', on); });
    node.neighbours.forEach(function (n) { n.el.classList.toggle('is-linked', on); });
  }

  nodes.forEach(function (node) {
    node.el.addEventListener('mouseenter', function () { light(node, true); });
    node.el.addEventListener('mouseleave', function () { light(node, false); });
    node.el.addEventListener('focus', function () { light(node, true); });
    node.el.addEventListener('blur', function () { light(node, false); });
  });

  // Plant a little flag on the newest landmark.
  var newest = nodes.reduce(function (best, n) { return n.date > best.date ? n : best; }, nodes[0]);
  newest.el.classList.add('atlas-pin--newest');
})();

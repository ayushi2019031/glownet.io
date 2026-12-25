---
layout: post
title: "Things I Love"
permalink: /musings/things-i-love/
glyph: sprout
tags: [little-joys]
excerpt: "A running list of the small things that make me happy."
---

A running list of the small things that make me happy.

1. Raspberry sorbet
2. Mixed berry crush ice cream at Big Chill Cakery
3. Walking outside when the breeze is cool and the sun shines bright
4. Reading books from different genres
5. Finding myself doing something well after months of work
6. A deep slumber
7. Dancing (though I am too shy to do it in public)
8. Maintaining this website
9. Cats and cows
10. Learning math
11. In-depth analysis of ML/AI models: using mathematical equations to understand why they work and why they don't
12. Helping people learn better
13. Reading the newspaper
14. English pop songs
15. Bollywood songs from the 2010s
16. Clicking photographs of flowers
17. Pasta
18. Banana muffins, and chocolate muffins too
19. Silken tofu
20. The satisfaction of cleaning up code :)
21. Using Claude for learning
22. Rivers: watching one flow and dipping my feet in it
23. Standing in the ocean
24. Mogre ke phool (jasmine flowers)
25. My hair on the day I wash it
26. Berry-scented perfumes and creams
27. Watching *Supernatural*
28. Dreaming of paragliding in the Alps someday
29. Playing strategy games, like chess, Google's game where a cute cat completes goals in four different cities, Sneaky Sasquatch and Snake.io
30. K-dramas
31. All shades of blue
32. <span class="secret-item" data-secret='{"s":"2oGRlZRyL/Ku3iCrvCwNzQ==","i":"vVhLF59sH7RUSvua","c":"XYgjbhROJQTsThH7z68814I1BNFByY6MXbpaGIxbj4p5aq6Z7OiHrtuRVMZnL4w4lISvZ29LJTLLdMq59z7DqJ2oYMxngbevolhUZXsTo7JGaeCFq3xPvhXTrgefscYp77/j5KnvTRWWhsNj8H3J5leqsgOvsbNOwHcwJepLGO/vhuPp2z23Bu8CEsO0TWJ358RlG4nWLu54EPyZYTwZ2JR4Sgf7WkzhDlNBzqV0EX433LAvArg+T71mcSDq2xm83OWHTw=="}'><span class="secret-text">✱✱✱✱✱✱✱✱</span> <span class="secret-unlock"><input type="password" class="secret-word" placeholder="secret word" aria-label="Secret word" autocomplete="off" size="12"> <button type="button" class="secret-btn">Unlock</button> <span class="secret-msg" aria-live="polite"></span></span></span>

*I will keep adding to this list as I remember and discover more.*

<script>
(function () {
  var b64 = function (s) { return Uint8Array.from(atob(s), function (c) { return c.charCodeAt(0); }); };
  document.querySelectorAll('.secret-item').forEach(function (el) {
    var d = JSON.parse(el.dataset.secret);
    var input = el.querySelector('.secret-word');
    var msg = el.querySelector('.secret-msg');
    var unlock = async function () {
      try {
        var enc = new TextEncoder();
        var base = await crypto.subtle.importKey('raw', enc.encode(input.value.trim().toLowerCase()), 'PBKDF2', false, ['deriveKey']);
        var key = await crypto.subtle.deriveKey({ name: 'PBKDF2', salt: b64(d.s), iterations: 250000, hash: 'SHA-256' }, base, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
        var pt = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: b64(d.i) }, key, b64(d.c));
        el.querySelector('.secret-text').textContent = new TextDecoder().decode(pt);
        el.querySelector('.secret-unlock').remove();
      } catch (e) {
        msg.textContent = 'Not quite.';
        input.select();
      }
    };
    el.querySelector('.secret-btn').addEventListener('click', unlock);
    input.addEventListener('keydown', function (e) { if (e.key === 'Enter') unlock(); });
  });
})();
</script>

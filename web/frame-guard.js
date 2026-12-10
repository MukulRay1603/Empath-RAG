// Runs before the page renders. GitHub Pages cannot send a header that forbids
// framing, and CSP frame-ancestors is ignored in a meta tag, so the page checks
// for itself. Inside another site's frame it shows only the crisis numbers and
// a link to open the real site: another page could otherwise lay its own
// content over this one.
(function () {
  var framed;
  try {
    framed = window.self !== window.top;
  } catch (e) {
    framed = true;
  }
  if (framed) document.documentElement.classList.add("is-framed");
})();

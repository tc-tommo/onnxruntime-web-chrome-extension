document.getElementById('openOffscreen').addEventListener('click', () => {
  chrome.tabs.create({ url: chrome.runtime.getURL('offscreen.html') });
});

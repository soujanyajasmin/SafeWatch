// Progressive Web App Registration & Push Notification Request
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/static/sw.js')
      .then((reg) => {
        // Service worker registered
      })
      .catch((err) => {
        console.warn('SW registration failed: ', err);
      });
  });
}

function requestPushPermission() {
  if ('Notification' in window) {
    Notification.requestPermission().then((permission) => {
      if (permission === 'granted') {
        alert("Push notifications enabled for SafeWatch!");
      }
    });
  }
}

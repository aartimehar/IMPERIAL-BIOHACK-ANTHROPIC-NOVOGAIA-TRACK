// Where the website finds the figure reader (the PeakLift API).
//
// On Vercel the API is on Render (see render.yaml). When the page is served
// by the API itself (`uv run peaklift` locally, or the Docker image), the API
// is on the same site, so the address stays empty. If you add a custom
// domain on Vercel, add it to the list below.
const ON_VERCEL = location.hostname.endsWith(".vercel.app");
window.PEAKLIFT_CONFIG = {
  apiBase: ON_VERCEL ? "https://peaklift-api.onrender.com" : "",
};

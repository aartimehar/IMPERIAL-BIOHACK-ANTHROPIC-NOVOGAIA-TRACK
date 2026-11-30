// Where the website finds the figure reader (the PeakLift API).
//
// "" means the same site that serves this page: right when you run
// `uv run peaklift` locally, or the Docker image, which serves both.
// On Vercel, set it to your API's address, for example
//   apiBase: "https://your-name-peaklift.hf.space"
// and list the Vercel site's address in the API's PEAKLIFT_ALLOWED_ORIGINS.
window.PEAKLIFT_CONFIG = {
  apiBase: "",
};

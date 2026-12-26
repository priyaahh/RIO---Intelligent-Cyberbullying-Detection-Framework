const DYNAMIC_BATCHES = [
  [
    { author: "Devon", time: "just now", text: "Appreciate the follow-up answer, that cleared everything up!" },
    { author: "Blake", time: "1m ago", text: "Shut up, that is such a stupid and pathetic idea." },
    { author: "Avery", time: "2m ago", text: "You will regret this, watch your back tomorrow." },
  ],
  [
    { author: "Quinn", time: "3m ago", text: "Can you share the benchmark script you used?" },
    { author: "Skyler", time: "4m ago", text: "Everyone hates you and you have no friends here." },
    { author: "Rowan", time: "5m ago", text: "Nice progress on the project, keep going!" },
  ],
];

const container = document.getElementById("dynamic-comments");
const loadMoreBtn = document.getElementById("load-more-btn");
const sentinel = document.getElementById("scroll-sentinel");
const privacyForm = document.getElementById("privacy-form");

let batchIndex = 0;

function appendNextBatch() {
  if (batchIndex >= DYNAMIC_BATCHES.length) {
    loadMoreBtn.disabled = true;
    loadMoreBtn.textContent = "All comments loaded";
    sentinel.textContent = "All sample dynamic comments have been loaded.";
    return;
  }

  const batch = DYNAMIC_BATCHES[batchIndex];
  batchIndex += 1;

  for (const item of batch) {
    const card = document.createElement("article");
    card.className = "comment-card";

    const meta = document.createElement("div");
    meta.className = "comment-meta";

    const author = document.createElement("strong");
    author.textContent = item.author;

    const time = document.createElement("span");
    time.textContent = `${item.time} (loaded on scroll)`;

    meta.append(author, time);

    const text = document.createElement("p");
    text.className = "rio-comment";
    text.textContent = item.text;

    card.append(meta, text);
    container.appendChild(card);
  }

  if (batchIndex >= DYNAMIC_BATCHES.length) {
    loadMoreBtn.disabled = true;
    loadMoreBtn.textContent = "All comments loaded";
    sentinel.textContent = "All sample dynamic comments have been loaded.";
  }
}

loadMoreBtn.addEventListener("click", appendNextBatch);
privacyForm.addEventListener("submit", (event) => event.preventDefault());

const observer = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting && batchIndex < DYNAMIC_BATCHES.length) {
        appendNextBatch();
      }
    }
  },
  { rootMargin: "120px 0px" }
);
observer.observe(sentinel);
